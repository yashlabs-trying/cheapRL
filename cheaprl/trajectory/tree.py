"""Branch-aware trajectory execution tree.

A trajectory is a path in this tree. Every node is immutable; branching creates
a new node whose token prefix extends its parent's. Shared ancestors are stored
once and resolved by walking up the parent chain, so a fork never copies the KV
prefix, the environment snapshot, or any tool artifact.

Operations required by the engine:
    create_root / fork / append_transition / snapshot / restore
    resolve_artifact / invalidate / verify / release

Guarantees enforced by `verify()`:
  * every parent exists and no cycle exists;
  * a child's token prefix starts with its parent's full token prefix;
  * node ids are content-derived (deterministic re-derivation matches);
  * artifact refcounts in the store equal the number of local owners
    (when `strict_refcount=True`, i.e. the store is used only by this tree).

Semantics are preserved by construction: forking does not mutate the parent,
and the environment/KV layers must independently prove that their shared state
is immutable (see `cheaprl.inference` and `cheaprl.environments`).
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Optional

from ..artifacts.store import ArtifactMissing, ArtifactStore


class TreeError(RuntimeError):
    pass


class NodeNotFound(TreeError):
    pass


@dataclass(frozen=True)
class ModelIdentity:
    name: str
    revision: str = "local"
    adapter: str = "base"

    def key(self) -> tuple[str, str, str]:
        return (self.name, self.revision, self.adapter)


@dataclass(frozen=True)
class ArtifactRef:
    name: str
    digest: str
    size: int


@dataclass(frozen=True)
class Node:
    id: str
    parent_id: Optional[str]
    seq: int
    task_id: str
    model: ModelIdentity
    policy_version: int
    tokens: tuple[int, ...]
    env_snapshot: Optional[str]
    tool_history: tuple[dict, ...]
    fs_state: tuple[tuple[str, str], ...]
    deps: tuple[tuple[str, str], ...]
    rng_state: str
    local_artifacts: tuple[ArtifactRef, ...]
    reward: Optional[float]
    valid: bool
    reason: str
    created_at: float
    meta: tuple[tuple[str, str], ...] = ()

    @property
    def depth(self) -> int:
        return len(self.tool_history)

    @property
    def token_count(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class Snapshot:
    node_id: str
    payload_digest: str
    token_count: int
    env_snapshot: Optional[str]
    created_at: float


@dataclass
class TreeStats:
    nodes: int
    leaves: int
    branches: int
    token_slots: int
    shared_token_slots: int
    unique_token_slots: int
    artifact_slots: int
    shared_artifact_bytes: int
    stored_artifact_bytes: int
    invalid_nodes: int


def _digest_json(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=list).encode()).hexdigest()


class TrajectoryTree:
    def __init__(self, store: ArtifactStore, *, model: Optional[ModelIdentity] = None,
                 memory_budget_bytes: Optional[int] = None, nonce: str = ""):
        self.store = store
        self.model = model
        self.memory_budget_bytes = memory_budget_bytes
        self.nonce = nonce
        self._nodes: dict[str, Node] = {}
        self._children: dict[str, list[str]] = {}
        self._seq = 0
        self._lock = threading.RLock()
        self._created = 0
        self._released = 0
        self._snapshots: dict[str, int] = {}

    # -- creation --------------------------------------------------------
    def _new_id(self, payload: dict) -> str:
        return _digest_json({"nonce": self.nonce, **payload})

    def _instantiate(
        self,
        *,
        parent_id: Optional[str],
        task_id: str,
        model: ModelIdentity,
        policy_version: int,
        tokens: tuple[int, ...],
        env_snapshot: Optional[str],
        tool_history: tuple[dict, ...],
        fs_state: dict[str, str],
        deps: dict[str, str],
        rng_state: str,
        artifacts: dict[str, bytes | str],
        reward: Optional[float],
        reason: str,
        meta: dict[str, str],
    ) -> Node:
        with self._lock:
            self._seq += 1
            seq = self._seq
            fs_state_t = tuple(sorted(fs_state.items()))
            deps_t = tuple(sorted(deps.items()))
            meta_t = tuple(sorted(meta.items()))
            refs: list[ArtifactRef] = []
            content: dict[str, str] = {}
            for name, val in artifacts.items():
                if isinstance(val, (bytes, bytearray, memoryview)):
                    digest = self.store.put(bytes(val), meta={"trajectory": task_id, "name": name}, refcount=0)
                    size = len(val)
                else:
                    digest = val
                    if not self.store.has(digest):
                        raise ArtifactMissing(digest)
                    size = self.store.info(digest).size
                refs.append(ArtifactRef(name, digest, size))
                content[name] = digest
            refs.sort(key=lambda r: r.name)
            payload = {
                "parent": parent_id,
                "seq": seq,
                "task": task_id,
                "model": list(model.key()),
                "policy": policy_version,
                "tokens": list(tokens),
                "env": env_snapshot,
                "history": [tool_history],
                "fs": fs_state_t,
                "deps": deps_t,
                "rng": rng_state,
                "artifacts": [(r.name, r.digest) for r in refs],
                "reward": reward,
                "meta": meta_t,
            }
            node_id = self._new_id(payload)
            if node_id in self._nodes:
                raise TreeError(f"node id collision: {node_id}")
            node = Node(
                id=node_id, parent_id=parent_id, seq=seq, task_id=task_id, model=model,
                policy_version=policy_version, tokens=tokens, env_snapshot=env_snapshot,
                tool_history=tool_history, fs_state=fs_state_t, deps=deps_t, rng_state=rng_state,
                local_artifacts=tuple(refs), reward=reward, valid=True, reason=reason,
                created_at=time.time(), meta=meta_t,
            )
            for r in refs:
                self.store.ref(r.digest)
            self._nodes[node_id] = node
            self._children.setdefault(node_id, [])
            if parent_id is not None:
                if parent_id not in self._nodes:
                    raise NodeNotFound(parent_id)
                self._children.setdefault(parent_id, []).append(node_id)
            self._created += 1
            self._enforce_budget()
            return node

    def create_root(
        self,
        task_id: str,
        *,
        tokens: Iterable[int] = (),
        model: Optional[ModelIdentity] = None,
        policy_version: int = 0,
        env_snapshot: Optional[str] = None,
        tool_history: Iterable[dict] = (),
        fs_state: Optional[dict[str, str]] = None,
        deps: Optional[dict[str, str]] = None,
        rng_state: str = "0",
        artifacts: Optional[dict[str, bytes | str]] = None,
        reward: Optional[float] = None,
        meta: Optional[dict[str, str]] = None,
    ) -> Node:
        model = model or self.model or ModelIdentity("unknown")
        return self._instantiate(
            parent_id=None, task_id=task_id, model=model, policy_version=policy_version,
            tokens=tuple(tokens), env_snapshot=env_snapshot, tool_history=tuple(tool_history),
            fs_state=fs_state or {}, deps=deps or {}, rng_state=rng_state,
            artifacts=artifacts or {}, reward=reward, reason="root", meta=meta or {},
        )

    def fork(self, node_id: str, *, reason: str = "fork", rng_state: Optional[str] = None,
             policy_version: Optional[int] = None, model: Optional[ModelIdentity] = None,
             artifacts: Optional[dict[str, bytes | str]] = None,
             env_snapshot: Optional[str] = None, meta: Optional[dict[str, str]] = None) -> Node:
        parent = self.require(node_id)
        return self._instantiate(
            parent_id=node_id, task_id=parent.task_id,
            model=model or parent.model,
            policy_version=parent.policy_version if policy_version is None else policy_version,
            tokens=parent.tokens, env_snapshot=env_snapshot if env_snapshot is not None else parent.env_snapshot,
            tool_history=parent.tool_history, fs_state=dict(parent.fs_state), deps=dict(parent.deps),
            rng_state=parent.rng_state if rng_state is None else rng_state,
            artifacts=artifacts or {}, reward=None, reason=reason, meta=meta or {},
        )

    def append_transition(
        self,
        node_id: str,
        *,
        tokens: Iterable[int],
        tool: Optional[dict] = None,
        fs_state: Optional[dict[str, str]] = None,
        deps: Optional[dict[str, str]] = None,
        env_snapshot: Optional[str] = None,
        artifacts: Optional[dict[str, bytes | str]] = None,
        reward: Optional[float] = None,
        rng_state: Optional[str] = None,
        meta: Optional[dict[str, str]] = None,
    ) -> Node:
        parent = self.require(node_id)
        new_tokens = parent.tokens + tuple(tokens)
        hist = parent.tool_history + ((tool,) if tool is not None else ())
        return self._instantiate(
            parent_id=node_id, task_id=parent.task_id, model=parent.model,
            policy_version=parent.policy_version, tokens=new_tokens,
            env_snapshot=env_snapshot if env_snapshot is not None else parent.env_snapshot,
            tool_history=hist, fs_state=fs_state or dict(parent.fs_state),
            deps=deps or dict(parent.deps), rng_state=parent.rng_state if rng_state is None else rng_state,
            artifacts=artifacts or {}, reward=reward, reason="transition", meta=meta or {},
        )

    # -- environment snapshots ------------------------------------------
    def snapshot(self, node_id: str, payload: bytes) -> Snapshot:
        node = self.require(node_id)
        digest = self.store.put(payload, meta={"kind": "env_snapshot", "task": node.task_id})
        # The Snapshot object owns one reference; the node payload stays
        # immutable so its content-derived id remains valid.
        with self._lock:
            self.store.ref(digest)
            self._snapshots[digest] = self._snapshots.get(digest, 0) + 1
        return Snapshot(node_id, digest, node.token_count, node.env_snapshot, time.time())

    def release_snapshot(self, snapshot: Snapshot) -> None:
        with self._lock:
            n = self._snapshots.get(snapshot.payload_digest, 0)
            if n <= 0:
                return
            self._snapshots.pop(snapshot.payload_digest, None)
            self.store.unref(snapshot.payload_digest)

    def restore(self, snapshot: Snapshot, *, reason: str = "restore") -> Node:
        node = self.require(snapshot.node_id)
        if not self.store.has(snapshot.payload_digest):
            raise ArtifactMissing(snapshot.payload_digest)
        return self._instantiate(
            parent_id=node.parent_id, task_id=node.task_id, model=node.model,
            policy_version=node.policy_version, tokens=node.tokens, env_snapshot=snapshot.env_snapshot,
            tool_history=node.tool_history, fs_state=dict(node.fs_state), deps=dict(node.deps),
            rng_state=node.rng_state, artifacts={"__snapshot__" + snapshot.payload_digest[:12]: snapshot.payload_digest},
            reward=None, reason=reason, meta={"restored_from": snapshot.node_id},
        )

    # -- reads -----------------------------------------------------------
    def require(self, node_id: str) -> Node:
        with self._lock:
            try:
                return self._nodes[node_id]
            except KeyError:
                raise NodeNotFound(node_id) from None

    def get(self, node_id: str) -> Optional[Node]:
        with self._lock:
            return self._nodes.get(node_id)

    def children(self, node_id: str) -> list[Node]:
        with self._lock:
            return [self._nodes[c] for c in self._children.get(node_id, [])]

    def path(self, node_id: str) -> list[Node]:
        out = []
        cur = self.require(node_id)
        while True:
            out.append(cur)
            if cur.parent_id is None:
                break
            cur = self.require(cur.parent_id)
        return list(reversed(out))

    def subtree(self, node_id: str) -> list[Node]:
        out, todo = [], [node_id]
        while todo:
            n = todo.pop()
            out.append(self.require(n))
            todo.extend(self._children.get(n, ()))
        return out

    def leaves(self) -> list[Node]:
        with self._lock:
            return [n for nid, n in self._nodes.items() if not self._children.get(nid)]

    def resolve_artifact(self, node_id: str, name: str) -> tuple[str, bytes]:
        cur = self.require(node_id)
        while True:
            for r in cur.local_artifacts:
                if r.name == name:
                    return r.digest, self.store.get(r.digest, verify=True)
            if cur.parent_id is None:
                raise ArtifactMissing(f"{name!r} not on the path of {node_id}")
            cur = self.require(cur.parent_id)

    def resolve_ref(self, node_id: str, name: str) -> ArtifactRef:
        cur = self.require(node_id)
        while True:
            for r in cur.local_artifacts:
                if r.name == name:
                    return r
            if cur.parent_id is None:
                raise ArtifactMissing(f"{name!r} not on the path of {node_id}")
            cur = self.require(cur.parent_id)

    def history(self, node_id: str) -> list[dict]:
        return [dict(h) for h in self.require(node_id).tool_history]

    def find_prefix(self, tokens: Iterable[int], *, task_id: Optional[str] = None) -> Optional[Node]:
        t = tuple(tokens)
        best = None
        for n in self._nodes.values():
            if task_id is not None and n.task_id != task_id:
                continue
            if n.valid and len(n.tokens) <= len(t) and t[: len(n.tokens)] == n.tokens:
                if best is None or len(n.tokens) > len(best.tokens):
                    best = n
        return best

    # -- invalidation ----------------------------------------------------
    def invalidate(self, node_id: str, *, reason: str = "invalidated",
                   predicate: Optional[Callable[[Node], bool]] = None) -> int:
        n = 0
        for node in self.subtree(node_id):
            if predicate is not None and not predicate(node):
                continue
            with self._lock:
                cur = self._nodes[node.id]
                if cur.valid:
                    self._nodes[node.id] = replace(cur, valid=False, reason=reason)
                    n += 1
        return n

    def invalidate_task(self, task_id: str, *, reason: str = "task invalidated") -> int:
        return sum(self.invalidate(n.id, reason=reason) for n in list(self._nodes.values())
                   if n.task_id == task_id and n.parent_id is None)

    def invalidate_stale(
        self,
        *,
        model: Optional[ModelIdentity] = None,
        policy_version: Optional[int] = None,
        max_age_s: Optional[float] = None,
    ) -> int:
        now = time.time()
        n = 0
        for node in list(self._nodes.values()):
            stale = (
                (model is not None and node.model.key() != model.key())
                or (policy_version is not None and node.policy_version < policy_version)
                or (max_age_s is not None and now - node.created_at > max_age_s)
            )
            if stale and node.valid:
                self.invalidate(node.id, reason="stale")
                n += 1
        return n

    # -- lifecycle -------------------------------------------------------
    def release(self, node_id: str) -> int:
        """Release a subtree. Artifacts owned by released nodes are dereferenced."""
        nodes = self.subtree(node_id)
        ids = {n.id for n in nodes}
        for n in nodes:
            if any(c not in ids for c in self._children.get(n.id, ())):
                raise TreeError(f"cannot release {n.id}: it has live children outside the subtree")
        with self._lock:
            for n in reversed(nodes):
                for r in n.local_artifacts:
                    self.store.unref(r.digest)
                self._nodes.pop(n.id, None)
                self._children.pop(n.id, None)
                self._released += 1
            for n in nodes:
                if n.parent_id in self._children:
                    self._children[n.parent_id] = [c for c in self._children[n.parent_id] if c not in ids]
        return len(nodes)

    def verify(self, *, strict_refcount: bool = False) -> dict:
        counts: dict[str, int] = {}
        token_errors = 0
        structural = 0
        for n in self._nodes.values():
            if n.parent_id is not None:
                p = self._nodes.get(n.parent_id)
                if p is None:
                    structural += 1
                elif n.tokens[: len(p.tokens)] != p.tokens:
                    token_errors += 1
            # deterministic re-derivation
            payload = {
                "parent": n.parent_id, "seq": n.seq, "task": n.task_id,
                "model": list(n.model.key()), "policy": n.policy_version, "tokens": list(n.tokens),
                "env": n.env_snapshot, "history": [n.tool_history], "fs": n.fs_state,
                "deps": n.deps, "rng": n.rng_state,
                "artifacts": [(r.name, r.digest) for r in n.local_artifacts],
                "reward": n.reward, "meta": n.meta,
            }
            if self._new_id(payload) != n.id:
                structural += 1
            for r in n.local_artifacts:
                counts[r.digest] = counts.get(r.digest, 0) + 1
        for d, c in self._snapshots.items():
            counts[d] = counts.get(d, 0) + c
        missing = [d for d in counts if not self.store.has(d)]
        ref_mismatch = []
        if strict_refcount:
            for d, c in counts.items():
                try:
                    if self.store.info(d).refcount != c:
                        ref_mismatch.append((d, c, self.store.info(d).refcount))
                except ArtifactMissing:
                    pass
        cycles = self._find_cycle()
        return {
            "ok": not (structural or token_errors or missing or ref_mismatch or cycles),
            "nodes": len(self._nodes),
            "structural_errors": structural,
            "token_prefix_errors": token_errors,
            "missing_artifacts": missing,
            "refcount_mismatches": ref_mismatch,
            "cycles": cycles,
        }

    def _find_cycle(self) -> list[str]:
        seen: set[str] = set()
        done: set[str] = set()
        bad: list[str] = []

        def visit(nid: str) -> None:
            if nid in done:
                return
            if nid in seen:
                bad.append(nid)
                return
            seen.add(nid)
            n = self._nodes.get(nid)
            if n and n.parent_id:
                visit(n.parent_id)
            seen.discard(nid)
            done.add(nid)

        for nid in self._nodes:
            visit(nid)
        return bad

    def stats(self) -> TreeStats:
        nodes = list(self._nodes.values())
        leaves = len(self.leaves()) if nodes else 0
        branches = sum(1 for n in self._nodes.values() if len(self._children.get(n.id, ())) > 1)
        token_slots = sum(n.token_count for n in nodes)
        # tokens are shared if at least one child reuses them
        shared = 0
        for n in nodes:
            if self._children.get(n.id):
                shared += n.token_count
        sized: dict[str, int] = {}
        for n in nodes:
            for r in n.local_artifacts:
                sized[r.digest] = r.size
        # an artifact is "used" by every node whose path includes its owner;
        # storing it once is the saving
        uses: dict[str, int] = {}
        for n in nodes:
            seen: set[str] = set()
            cur: Optional[Node] = n
            while cur is not None:
                for r in cur.local_artifacts:
                    if r.digest not in seen:
                        seen.add(r.digest)
                        uses[r.digest] = uses.get(r.digest, 0) + 1
                cur = self._nodes.get(cur.parent_id) if cur.parent_id else None
        for d, c in self._snapshots.items():
            if d not in sized:
                sized[d] = self.store.info(d).size
                uses[d] = 0
        stored = sum(sized.values())
        shared_bytes = sum(sized[d] * (u - 1) for d, u in uses.items())
        return TreeStats(
            nodes=len(nodes), leaves=leaves, branches=branches, token_slots=token_slots,
            shared_token_slots=shared, unique_token_slots=token_slots - shared,
            artifact_slots=sum(len(n.local_artifacts) for n in nodes),
            shared_artifact_bytes=shared_bytes, stored_artifact_bytes=stored,
            invalid_nodes=sum(1 for n in nodes if not n.valid),
        )

    def memory_bytes(self) -> int:
        total = 0
        seen: set[str] = set()
        for n in self._nodes.values():
            total += sys.getsizeof(n) + 64 * n.token_count + 128 * len(n.tool_history)
            for r in n.local_artifacts:
                if r.digest not in seen:
                    seen.add(r.digest)
                    total += r.size
        for d in self._snapshots:
            if d not in seen:
                seen.add(d)
                total += self.store.info(d).size
        return total

    def _enforce_budget(self) -> None:
        if self.memory_budget_bytes is None:
            return
        while self.memory_bytes() > self.memory_budget_bytes:
            # evict invalid leaves first, then the oldest invalid node
            victims = [n for n in self._nodes.values() if not n.valid and not self._children.get(n.id)]
            if not victims:
                raise TreeError(
                    f"trajectory memory budget exceeded: {self.memory_bytes()} > {self.memory_budget_bytes}"
                )
            self.release(min(victims, key=lambda n: n.seq).id)

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "nonce": self.nonce,
            "model": list(self.model.key()) if self.model else None,
            "nodes": [
                {
                    "id": n.id, "parent_id": n.parent_id, "seq": n.seq, "task_id": n.task_id,
                    "model": list(n.model.key()), "policy_version": n.policy_version,
                    "tokens": list(n.tokens), "env_snapshot": n.env_snapshot,
                    "tool_history": list(n.tool_history), "fs_state": dict(n.fs_state),
                    "deps": dict(n.deps), "rng_state": n.rng_state,
                    "local_artifacts": [[r.name, r.digest, r.size] for r in n.local_artifacts],
                    "reward": n.reward, "valid": n.valid, "reason": n.reason,
                    "created_at": n.created_at, "meta": dict(n.meta),
                }
                for n in self._nodes.values()
            ],
        }

    @classmethod
    def from_dict(cls, store: ArtifactStore, payload: dict) -> "TrajectoryTree":
        model = ModelIdentity(*payload["model"]) if payload.get("model") else None
        t = cls(store, model=model, nonce=payload.get("nonce", ""))
        for nd in sorted(payload["nodes"], key=lambda x: x["seq"]):
            node = Node(
                id=nd["id"], parent_id=nd["parent_id"], seq=nd["seq"], task_id=nd["task_id"],
                model=ModelIdentity(*nd["model"]), policy_version=nd["policy_version"],
                tokens=tuple(nd["tokens"]), env_snapshot=nd["env_snapshot"],
                tool_history=tuple(nd["tool_history"]), fs_state=tuple(sorted(nd["fs_state"].items())),
                deps=tuple(sorted(nd["deps"].items())), rng_state=nd["rng_state"],
                local_artifacts=tuple(ArtifactRef(*a) for a in nd["local_artifacts"]),
                reward=nd["reward"], valid=nd["valid"], reason=nd["reason"],
                created_at=nd["created_at"], meta=tuple(sorted(nd["meta"].items())),
            )
            t._nodes[node.id] = node
            t._children.setdefault(node.id, [])
            if node.parent_id:
                t._children.setdefault(node.parent_id, []).append(node.id)
            t._seq = max(t._seq, node.seq)
        return t
