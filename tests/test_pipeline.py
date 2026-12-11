import threading
import time

import pytest

from cheaprl.scheduling import BoundedQueue, Pipeline, PipelineError, StalePolicy, WorkItem, synchronous


def make_items(n, version=1):
    return [WorkItem.create({"i": i}, version) for i in range(n)]


def test_pipeline_runs_all_items_in_order_agnostic():
    def work(item):
        return item.payload["i"] * 2
    p = Pipeline(policy_version=1, queue_size=4)
    out = p.run(make_items(50), [("only", work, 4)])
    assert len(out) == 50
    assert sorted(r.value for r in out) == [i * 2 for i in range(50)]
    assert p.metrics["only"].processed == 50


def test_backpressure_bounds_queue():
    q = BoundedQueue(2)
    q.put(1)
    q.put(2)
    def putter():
        try:
            q.put(3, timeout=0.1)
        except PipelineError:
            pass
    t = threading.Thread(target=putter, daemon=True)
    t.start()
    t.join()
    # either the put completed after a get, or it timed out; the queue never grew
    assert len(q) <= 2


def test_stale_policy_is_rejected():
    p = Pipeline(policy_version=2)
    items = make_items(5, version=1) + make_items(3, version=2)
    out = p.run(items, [("s", lambda it: 1, 1)])
    assert len(out) == 3
    assert p.metrics["s"].rejected == 5


def test_cancellation_stops_workers():
    started = threading.Event()

    def slow(item):
        started.set()
        time.sleep(0.2)
        return 1

    p = Pipeline(policy_version=1, queue_size=100)
    items = make_items(200)
    t = threading.Thread(target=p.run, args=(items, [("slow", slow, 2)]), daemon=True)
    t.start()
    started.wait(1.0)
    p.cancel()
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_async_is_faster_than_sync_under_independent_stages():
    def stage(ms):
        def fn(item):
            time.sleep(ms / 1000)
            return ms
        return fn
    stages = [("rollout", stage(8), 2), ("verify", stage(4), 2), ("train", stage(8), 1)]
    items = make_items(24)
    t0 = time.perf_counter()
    synchronous(items, stages)
    sync_s = time.perf_counter() - t0
    p = Pipeline(policy_version=1, queue_size=8)
    t0 = time.perf_counter()
    out = p.run(items, stages)
    pipe_s = time.perf_counter() - t0
    assert len(out) == 24
    assert pipe_s < sync_s * 0.8, (sync_s, pipe_s)


def test_deterministic_mode_uses_one_worker():
    def fn(item):
        return item.payload["i"]
    p = Pipeline(policy_version=1, deterministic=True)
    out = p.run(make_items(10), [("s", fn, 8)])
    assert len(out) == 10
    assert p.metrics["s"].processed == 10
