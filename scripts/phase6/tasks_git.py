"""Category B: Git engineering templates on real disposable repositories (verified through git itself)."""
from __future__ import annotations

from tasks_common import PEOPLE, WORDS, heredoc, pick

OBS = ("echo '$ git status'; git status; echo; echo '$ git log --oneline --graph --all --decorate'; "
       "git log --oneline --graph --all --decorate; echo; echo '$ git branch'; git branch")


def init():
    return "git init -q -b main --template= .\n"


def commit(files: dict, msg: str, add_all=True) -> str:
    s = "".join(heredoc(p, c) for p, c in files.items())
    return s + ("git add -A\n" if add_all else "") + f"git commit -q -m {msg!r}\n"


def lines(rng, n, prefix):
    return "\n".join(f"{prefix}_{i} = {rng.randint(1, 99)}" for i in range(n)) + "\n"


def log_check(branch, msgs, what):
    return (f"check(git('log', '--format=%s', '{branch}').splitlines() == {list(reversed(msgs))!r}, "
            f"'{what}: history of {branch} is wrong')\n")


def base_history(rng, n=3):
    words = pick(rng, WORDS, n)
    hist, files = [], {}
    s = init()
    for i, w in enumerate(words):
        f = f"{w}.txt"
        files[f] = f"{w} v1\n"
        msg = f"add {w}"
        s += commit({f: files[f]}, msg)
        hist.append(msg)
    return s, hist, files


# ---------------------------------------------------------------- B1 create branch at an older commit (L1)
def b_branch_at(rng):
    s, hist, files = base_history(rng, rng.randint(3, 5))
    target = rng.randrange(0, len(hist) - 1)
    b = pick(rng, ["hotfix", "release", "review", "audit", "patch"]) + "-" + pick(rng, WORDS)
    v = (f"check(git('symbolic-ref', '--short', 'HEAD') == '{b}', 'not on branch {b}')\n"
         f"check(git('log', '-1', '--format=%s', '{b}') == {hist[target]!r}, '{b} points at the wrong commit')\n"
         + log_check("main", hist, "main must be unchanged")
         + "check(status() == '', 'working tree not clean')\n")
    return dict(objective=f"Create a branch named `{b}` that points at the commit with message \"{hist[target]}\" "
                          f"(not the latest commit) and switch to it. Do not change `main`.",
                files={}, setup=s, observe=OBS,
                verify=v, reference=f"git switch -c {b} \"$(git log --format=%H --grep='^{hist[target]}$' main)\"\n")


# ---------------------------------------------------------------- B2 commit only some changes (L1)
def b_partial_commit(rng):
    s, hist, files = base_history(rng, 3)
    f1, f2 = pick(rng, sorted(files), 2)
    new1, new2 = f"{f1[:-4]} v2 {rng.randint(10, 99)}\n", f"{f2[:-4]} draft {rng.randint(10, 99)}\n"
    s += heredoc(f1, new1) + heredoc(f2, new2)
    msg = f"update {f1[:-4]}"
    v = (f"check(git('log', '-1', '--format=%s') == {msg!r}, 'latest commit message wrong')\n"
         f"check(git('show', '--format=', '--name-only', 'HEAD').split() == [{f1!r}], 'the commit must contain only {f1}')\n"
         f"check(git('show', 'HEAD:{f1}') + '\\n' == {new1!r}, '{f1} committed content wrong')\n"
         f"check(read({f2!r}) == {new2!r}, '{f2} working copy changed')\n"
         f"check(git('show', 'HEAD:{f2}') + '\\n' == {files[f2]!r}, '{f2} must not be committed')\n"
         + log_check("HEAD~1", hist, "earlier history"))
    return dict(objective=f"Commit the current changes to `{f1}` with the message \"{msg}\". The changes to `{f2}` "
                          f"are unfinished: leave them uncommitted in the working tree.",
                files={}, setup=s, observe=OBS + "; echo; echo '$ git diff'; git diff",
                verify=v, reference=f"git add {f1}\ngit commit -q -m '{msg}'\n")


# ---------------------------------------------------------------- B3 move a commit off main (L2)
def b_move_commit(rng):
    s, hist, files = base_history(rng, 3)
    w = pick(rng, WORDS)
    feat = f"feature-{w}"
    msg = f"experimental {w} support"
    s += commit({f"{w}_exp.py": f"ENABLED = {rng.choice(['True', 'False'])}\n"}, msg)
    v = (log_check("main", hist, "main must lose the experimental commit")
         + log_check(feat, hist + [msg], "feature branch")
         + f"check(git('rev-parse', '{feat}~1') == git('rev-parse', 'main'), '{feat} must sit on top of main')\n"
         + "check(status() == '', 'working tree not clean')\n")
    return dict(objective=f"The latest commit \"{msg}\" was made on `main` by mistake. Move it to a new branch "
                          f"`{feat}` and remove it from `main` (main must end at the commit before it). "
                          f"Leave a clean working tree.",
                files={}, setup=s, observe=OBS,
                verify=v, reference=f"git branch {feat}\ngit reset -q --hard HEAD~1\n")


# ---------------------------------------------------------------- B4 cherry-pick one fix (L2)
def b_cherry_pick(rng):
    s, hist, files = base_history(rng, 2)
    w = pick(rng, sorted(files))[:-4]
    s += "git switch -q -c dev\n"
    s += commit({"feature_a.py": "def a():\n    return 1\n"}, "feat: add feature a")
    fixed = f"{w} v1 fixed {rng.randint(100, 999)}\n"
    fix_msg = f"fix: correct {w} value"
    s += commit({f"{w}.txt": fixed}, fix_msg)
    s += commit({"wip.txt": "half done\n"}, "wip: unfinished work")
    s += "git switch -q main\n"
    v = (log_check("main", hist + [fix_msg], "main")
         + f"check(git('show', 'main:{w}.txt') + '\\n' == {fixed!r}, 'fix content missing on main')\n"
         + "check(git('ls-tree', '--name-only', 'main').split() == sorted(git('ls-tree', '--name-only', 'main').split()), 'tree')\n"
         + "check('feature_a.py' not in git('ls-tree', '--name-only', 'main').split(), 'feature a must not reach main')\n"
         + "check('wip.txt' not in git('ls-tree', '--name-only', 'main').split(), 'wip must not reach main')\n"
         + log_check("dev", hist + ["feat: add feature a", fix_msg, "wip: unfinished work"], "dev must be unchanged")
         + "check(status() == '', 'working tree not clean')\n")
    return dict(objective=f"Bring only the commit \"{fix_msg}\" from branch `dev` onto `main` (nothing else from dev). "
                          f"Do not modify `dev`.",
                files={}, setup=s, observe=OBS,
                verify=v, reference=f"git switch -q main\ngit cherry-pick \"$(git log --format=%H --grep='^{fix_msg}$' dev)\" >/dev/null\n")


# ---------------------------------------------------------------- B5 merge with a conflict, resolved by rule (L3)
def b_merge_conflict(rng):
    k1, k2 = pick(rng, ["timeout", "retries", "workers", "port", "batch", "level"], 2)
    v1a, v1b, v2a, v2b = [rng.randint(1, 900) for _ in range(4)]
    base = f"{k1} = 1\n{k2} = 1\nname = app\n"
    s = init() + commit({"config.ini": base}, "initial config")
    s += "git switch -q -c feature\n" + commit({"config.ini": f"{k1} = {v1b}\n{k2} = {v2b}\nname = app\n"}, "tune for feature")
    s += "git switch -q main\n" + commit({"config.ini": f"{k1} = {v1a}\n{k2} = {v2a}\nname = app\n"}, "tune for production")
    final = f"{k1} = {v1a}\n{k2} = {v2b}\nname = app\n"
    v = ("check(git('symbolic-ref', '--short', 'HEAD') == 'main', 'not on main')\n"
         "parents = git('log', '-1', '--format=%P', 'main').split()\n"
         "check(len(parents) == 2, 'main tip must be a merge commit')\n"
         "check(parents[1] == git('rev-parse', 'feature'), 'second parent must be feature')\n"
         f"check(git('show', 'main:config.ini') + '\\n' == {final!r}, 'merged config.ini wrong')\n"
         "check(status() == '', 'working tree not clean')\n"
         "check(not os.path.exists('.git/MERGE_HEAD'), 'merge not concluded')\n")
    ref = ("git merge feature >/dev/null 2>&1 || true\n" + heredoc("config.ini", final)
           + "git add config.ini\ngit commit -q --no-edit\n")
    return dict(objective=f"Merge branch `feature` into `main`. Resolve the conflict in config.ini by keeping the "
                          f"`{k1}` value from main and the `{k2}` value from feature. Commit the merge.",
                files={}, setup=s, observe=OBS + "; echo; echo '$ git diff main feature'; git diff main feature",
                verify=v, reference=ref)


# ---------------------------------------------------------------- B6 revert a bad commit without rewriting history (L2)
def b_revert(rng):
    s, hist, files = base_history(rng, 2)
    w = pick(rng, sorted(files))[:-4]
    bad = f"tweak {w} defaults"
    s += commit({f"{w}.txt": f"{w} BROKEN\n"}, bad)
    other = pick(rng, WORDS)
    later = f"add {other} notes"
    s += commit({f"{other}_notes.md": f"notes for {other}\n"}, later)
    v = (f"msgs = git('log', '--format=%s', 'main').splitlines()\n"
         f"check(msgs[1:] == {list(reversed(hist + [bad, later]))!r} and len(msgs) == {len(hist) + 3}, "
         "'history must be preserved with exactly one new commit on top')\n"
         f"check(git('show', 'main:{w}.txt') + '\\n' == {files[w + '.txt']!r}, 'bad change still present')\n"
         f"check(git('show', 'main:{other}_notes.md') + '\\n' == 'notes for {other}\\n', 'later commit lost')\n"
         "check(status() == '', 'working tree not clean')\n")
    return dict(objective=f"The commit \"{bad}\" broke `{w}.txt`. Undo that commit's change on `main` by adding a "
                          f"new commit (do not rewrite history; keep the later commits).",
                files={}, setup=s, observe=OBS,
                verify=v, reference=f"git revert --no-edit \"$(git log --format=%H --grep='^{bad}$')\" >/dev/null\n")


# ---------------------------------------------------------------- B7 tag a specific commit (L1)
def b_tag(rng):
    s, hist, files = base_history(rng, rng.randint(3, 5))
    target = rng.randrange(0, len(hist))
    tag = f"v{rng.randint(0, 3)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}"
    v = (f"check(git('rev-parse', '{tag}^{{commit}}') == git('log', '--format=%H', '--grep=^{hist[target]}$', 'main'), "
         f"'tag {tag} on wrong commit')\n" + log_check("main", hist, "main unchanged"))
    return dict(objective=f"Create the tag `{tag}` on the commit with message \"{hist[target]}\".",
                files={}, setup=s, observe=OBS,
                verify=v, reference=f"git tag {tag} \"$(git log --format=%H --grep='^{hist[target]}$')\"\n")


# ---------------------------------------------------------------- B8 recover from a half-finished merge (L3)
def b_abort_merge(rng):
    k = pick(rng, ["mode", "theme", "region", "tier"])
    s = init() + commit({"settings.txt": f"{k} = a\n"}, "initial settings")
    s += "git switch -q -c feature\n" + commit({"settings.txt": f"{k} = b\n"}, "feature settings")
    s += "git switch -q main\n" + commit({"settings.txt": f"{k} = c\n"}, "main settings")
    note = f"remember to ask {pick(rng, PEOPLE)} about {pick(rng, WORDS)}\n"
    s += "git merge feature >/dev/null 2>&1 || true\n" + heredoc("notes.txt", note)
    v = ("check(not os.path.exists('.git/MERGE_HEAD'), 'merge still in progress')\n"
         "check(git('symbolic-ref', '--short', 'HEAD') == 'main', 'not on main')\n"
         + log_check("main", ["initial settings", "main settings"], "main must be as before the merge")
         + f"check(read('settings.txt') == '{k} = c\\n', 'settings.txt must match main')\n"
         + f"check(read('notes.txt') == {note!r}, 'untracked notes.txt lost')\n"
         + "check(status() == '?? notes.txt', 'unexpected working tree state')\n")
    return dict(objective="Someone started merging `feature` into `main` and left it half-finished with conflicts. "
                          "Cancel the merge so `main` and its files are exactly as before the merge, and keep the "
                          "untracked file notes.txt.",
                files={}, setup=s, observe=OBS + "; echo; echo '$ cat settings.txt'; cat settings.txt",
                verify=v, reference="git merge --abort\n")


# ---------------------------------------------------------------- B9 rename a branch (L1)
def b_rename(rng):
    s, hist, files = base_history(rng, 2)
    old, new = f"feat-{pick(rng, WORDS)}", f"feature/{pick(rng, WORDS)}"
    s += f"git switch -q -c {old}\n" + commit({"x.txt": "x\n"}, "work on feature") + "git switch -q main\n"
    v = (f"check(git('rev-parse', '--verify', '-q', 'refs/heads/{old}', ok=False) == '', 'old branch still exists')\n"
         + log_check(new, hist + ["work on feature"], "renamed branch") + log_check("main", hist, "main unchanged"))
    return dict(objective=f"Rename the branch `{old}` to `{new}` (keep its commits).", files={}, setup=s, observe=OBS,
                verify=v, reference=f"git branch -m {old} {new}\n")


# ---------------------------------------------------------------- B10 squash a feature branch (L3)
def b_squash(rng):
    s, hist, files = base_history(rng, 2)
    w = pick(rng, WORDS)
    s += "git switch -q -c feature\n"
    contents = {}
    for i in range(3):
        contents[f"{w}.py"] = f"STEP = {i + 1}\n"
        s += commit({f"{w}.py": contents[f"{w}.py"]}, f"{w} step {i + 1}")
    s += commit({f"{w}_doc.md": f"# {w}\n"}, f"document {w}")
    msg = f"add {w} module"
    v = ("check(git('rev-parse', 'feature~1') == git('rev-parse', 'main'), 'feature must be one commit on top of main')\n"
         + f"check(git('log', '-1', '--format=%s', 'feature') == {msg!r}, 'squashed commit message wrong')\n"
         + f"check(git('show', 'feature:{w}.py') == 'STEP = 3', 'final content of {w}.py wrong')\n"
         + f"check(git('show', 'feature:{w}_doc.md') == '# {w}', 'doc missing')\n"
         + log_check("main", hist, "main unchanged")
         + "check(status() == '', 'working tree not clean')\n")
    return dict(objective=f"Squash all commits on branch `feature` (everything after `main`) into a single commit with "
                          f"the message \"{msg}\". The final files on `feature` must stay the same; do not change `main`.",
                files={}, setup=s, observe=OBS,
                verify=v, reference=f"git switch -q feature\ngit reset -q --soft main\ngit commit -q -m '{msg}'\n")


TEMPLATES = [
    ("B1_branch_at", 1, "train", b_branch_at),
    ("B2_partial_commit", 1, "train", b_partial_commit),
    ("B3_move_commit", 2, "train", b_move_commit),
    ("B4_cherry_pick", 2, "train", b_cherry_pick),
    ("B5_merge_conflict", 3, "train", b_merge_conflict),
    ("B6_revert", 2, "dev", b_revert),
    ("B7_tag", 1, "diag", b_tag),
    ("B8_abort_merge", 3, "diag", b_abort_merge),
    ("B9_rename_branch", 1, "blind", b_rename),
    ("B10_squash", 3, "blind", b_squash),
]
