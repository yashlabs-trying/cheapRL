"""Category E: dependency / environment templates (imports, packages, run scripts, version constraints, env files).
No network: every dependency is vendored or local, and verification runs the project's own entry points."""
from __future__ import annotations

from tasks_common import MODS, PEOPLE, WORDS, Reject, dedent, heredoc, pick, runshow, show

TREE = "echo '$ find . -type f | sort'; find . -type f -not -path './.git/*' | sort"


def run_ok(cmd, expected, what):
    return (f"rc, out, err = run({cmd!r})\n"
            f"check(rc == 0, {what + ' fails: '!r} + (out + err)[-300:])\n"
            f"check(out.strip() == {expected!r}, {what + ' prints the wrong output: '!r} + out[-200:])\n")


def unchanged(files: dict, paths):
    return "".join(f"check(read({p!r}) == {files[p]!r}, {p + ' must not change'!r})\n" for p in paths)


# ---------------------------------------------------------------- E1 wrong import path inside a package (L1)
def e_import_path(rng):
    pkg, sub = pick(rng, ["shop", "billing", "inventory", "crm"]), pick(rng, ["utils", "helpers", "core"])
    fn = pick(rng, ["discount", "fee", "rounding"])
    k = rng.randint(2, 9)
    files = {f"{pkg}/__init__.py": "", f"{pkg}/{sub}/__init__.py": "",
             f"{pkg}/{sub}/{fn}.py": f"def apply(x):\n    return x * {k}\n",
             "main.py": f"from {pkg}.{fn} import apply\n\nprint(apply({k + 1}))\n"}
    v = run_ok(["python3", "main.py"], str(k * (k + 1)), "main.py") + unchanged(files, [f"{pkg}/{sub}/{fn}.py"])
    ref = f"sed -i 's/^from {pkg}.{fn} import/from {pkg}.{sub}.{fn} import/' main.py\n"
    return dict(objective="`python3 main.py` fails with an import error. Fix the import so it runs (the package code is correct).",
                files=files, observe=TREE + "\n" + show("main.py") + "\n" + runshow("python3 main.py"), verify=v, reference=ref)


# ---------------------------------------------------------------- E2 vendored dependency needs PYTHONPATH (L1)
def e_vendor_path(rng):
    lib = pick(rng, ["tinyfmt", "minicolor", "slugger", "textwrapx"])
    word = pick(rng, WORDS)
    files = {f"vendor/{lib}/__init__.py": f"def render(s):\n    return '<' + s.upper() + '>'\n",
             "app.py": f"import {lib}\n\nprint({lib}.render({word!r}))\n",
             "run.sh": "#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")\"\npython3 app.py\n"}
    v = (run_ok(["bash", "run.sh"], f"<{word.upper()}>", "run.sh")
         + unchanged(files, ["app.py", f"vendor/{lib}/__init__.py"])
         + "rc, out, err = run(['python3', 'app.py'])\ncheck(rc != 0, 'do not copy or install the vendored package into the project root')\n")
    ref = heredoc("run.sh", "#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")\"\nPYTHONPATH=vendor python3 app.py\n")
    return dict(objective=f"`bash run.sh` fails because Python cannot find the vendored package `{lib}` in vendor/. "
                          f"Fix run.sh so the app finds it (do not move, copy or install the package, and do not edit app.py).",
                files=files, observe=TREE + "\n" + show("run.sh", "app.py") + "\n" + runshow("bash run.sh"), verify=v, reference=ref)


# ---------------------------------------------------------------- E3 version constraints vs available wheels (L2)
def e_constraints(rng):
    pkgs = pick(rng, ["alpha", "beta", "gamma", "delta", "kappa", "sigma"], 3)
    avail = {p: sorted({f"{rng.randint(1, 3)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}" for _ in range(4)},
                       key=lambda v: tuple(map(int, v.split(".")))) for p in pkgs}
    bad = pkgs[rng.randrange(3)]
    lines, good_lines = [], []
    for p in pkgs:
        best = avail[p][-1]
        major = best.split(".")[0]
        if p == bad:
            lines.append(f"{p}>={int(major) + 1}.0")
        else:
            lines.append(f"{p}>={avail[p][0]}")
        good_lines.append(f"{p}>={avail[p][0]}" if p != bad else f"{p}>={major}.0,<{int(major) + 1}.0")
    index = "\n".join(f"{p} {' '.join(avail[p])}" for p in pkgs) + "\n"
    resolver = dedent("""
        import re, sys
        index = {}
        for line in open("index.txt"):
            name, *versions = line.split()
            index[name] = [tuple(map(int, v.split("."))) for v in versions]
        def ok(v, spec):
            for part in spec.split(","):
                m = re.fullmatch(r"(>=|<=|==|<|>)(\\d+(?:\\.\\d+)*)", part.strip())
                if not m:
                    sys.exit("bad constraint: " + part)
                want = tuple(map(int, m.group(2).split(".")))
                want = want + (0,) * (3 - len(want))
                if not {">=": v >= want, "<=": v <= want, "==": v == want, "<": v < want, ">": v > want}[m.group(1)]:
                    return False
            return True
        for line in open("requirements.txt"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.fullmatch(r"([a-z]+)(.*)", line)
            name, spec = m.group(1), m.group(2)
            if name not in index:
                sys.exit("unknown package: " + name)
            found = [v for v in index[name] if ok(v, spec)] if spec else index[name]
            if not found:
                sys.exit("no version of %s satisfies %r" % (name, spec))
            print("%s==%s" % (name, ".".join(map(str, max(found)))))
    """)
    exp = "\n".join(f"{p}=={avail[p][-1]}" for p in pkgs)
    files = {"index.txt": index, "resolve.py": resolver, "requirements.txt": "\n".join(lines) + "\n"}
    v = (run_ok(["python3", "resolve.py"], exp, "resolve.py") + unchanged(files, ["index.txt", "resolve.py"])
         + f"req = [l.strip() for l in read('requirements.txt').splitlines() if l.strip() and not l.startswith('#')]\n"
         f"check(len(req) == 3 and all(l.startswith(p) for l, p in zip(req, {pkgs!r})), 'keep one line per package, same order')\n"
         f"check(any(c in req[{pkgs.index(bad)}] for c in '<='), 'keep a version constraint on {bad}')\n")
    return dict(objective=f"`python3 resolve.py` cannot resolve requirements.txt against the offline package index "
                          f"(index.txt). Fix the broken constraint so it resolves to the newest available version of "
                          f"each package. Keep a version constraint on every package; do not edit index.txt or resolve.py.",
                files=files, observe=show("requirements.txt", "index.txt") + "\n" + runshow("python3 resolve.py"),
                verify=v, reference=heredoc("requirements.txt", "\n".join(good_lines) + "\n"))


# ---------------------------------------------------------------- E4 broken entry-point script (L2)
def e_run_script(rng):
    mod = pick(rng, MODS)
    n = rng.randint(3, 9)
    variant = rng.randrange(3)
    files = {f"src/{mod}/__init__.py": "", f"src/{mod}/__main__.py": f"import sys\nprint('{mod} ok', int(sys.argv[1]) * 2)\n"}
    good = f"#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")/..\"\nPYTHONPATH=src python3 -m {mod} \"$@\"\n"
    if variant == 0:
        bad = f"#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")/..\"\npython3 src/{mod}/__main__.py\n"
    elif variant == 1:
        bad = f"#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")/..\"\nPYTHONPATH=source python3 -m {mod} \"$@\"\n"
    else:
        bad = f"#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")/..\"\nPYTHONPATH=src python -m {mod}.main \"$@\"\n"
    files["bin/run"] = bad
    v = (run_ok(["bash", "bin/run", str(n)], f"{mod} ok {2 * n}", f"bin/run {n}")
         + run_ok(["bash", "bin/run", "1"], f"{mod} ok 2", "bin/run 1")
         + unchanged(files, [f"src/{mod}/__main__.py"]))
    return dict(objective=f"`bash bin/run N` should run the package `{mod}` (in src/) with argument N and print "
                          f"\"{mod} ok\" followed by 2*N. It is broken. Fix bin/run (the package is correct).",
                files=files, observe=TREE + "\n" + show("bin/run", f"src/{mod}/__main__.py") + "\n" + runshow(f"bash bin/run {n}"),
                verify=v, reference=heredoc("bin/run", good))


# ---------------------------------------------------------------- E5 circular import (L3)
def e_circular(rng):
    a, b = pick(rng, ["models", "orders", "accounts"]), pick(rng, ["pricing", "taxes", "rules"])
    if a == b:
        raise Reject("same")
    rate = rng.randint(2, 25)
    price = rng.randint(10, 99)
    files = {
        f"{a}.py": dedent(f"""
            from {b} import with_tax

            RATE = {rate}


            class Item:
                def __init__(self, price):
                    self.price = price

                def total(self):
                    return with_tax(self.price)
        """),
        f"{b}.py": dedent(f"""
            from {a} import RATE


            def with_tax(amount):
                return amount + amount * RATE // 100
        """),
        "main.py": f"from {a} import Item\n\nprint(Item({price}).total())\n",
    }
    exp = str(price + price * rate // 100)
    probe = (f"import json, {b}, {a}\nprint(json.dumps([{b}.with_tax(200), {a}.Item(50).total()]))")
    v = (run_ok(["python3", "main.py"], exp, "main.py")
         + f"check(pyjson({probe!r}) == [{200 + 200 * rate // 100}, {50 + 50 * rate // 100}], 'importing {b} first must also work')\n")
    good_b = dedent(f"""
        def with_tax(amount):
            from {a} import RATE
            return amount + amount * RATE // 100
    """)
    return dict(objective=f"`python3 main.py` fails with an ImportError caused by a circular import between {a}.py and "
                          f"{b}.py. Fix it so main.py prints the item total, and both modules can be imported in any order. "
                          f"Keep the tax rate in {a}.RATE.",
                files=files, observe=show(f"{a}.py", f"{b}.py", "main.py") + "\n" + runshow("python3 main.py"),
                verify=v + f"check(pyjson('import json, {a}; print(json.dumps({a}.RATE))') == {rate}, 'RATE must stay in {a}')\n",
                reference=heredoc(f"{b}.py", good_b))


# ---------------------------------------------------------------- E6 .env configuration (L2)
def e_dotenv(rng):
    port = rng.randint(3000, 9000)
    region = pick(rng, ["eu-west", "us-east", "ap-south"])
    level = pick(rng, ["DEBUG", "INFO", "WARNING"])
    loader = dedent("""
        import os, sys
        env = {}
        for line in open(".env"):
            line = line.strip()
            if line and not line.startswith("#"):
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()
        missing = [k for k in ("APP_PORT", "APP_REGION", "LOG_LEVEL") if k not in env]
        if missing:
            sys.exit("missing settings: " + ", ".join(missing))
        if not env["APP_PORT"].isdigit():
            sys.exit("APP_PORT must be a number")
        print("starting on port %s in %s (log %s)" % (env["APP_PORT"], env["APP_REGION"], env["LOG_LEVEL"]))
    """)
    example = f"# copy to .env and adjust\nAPP_PORT=8080\nAPP_REGION=eu-west\nLOG_LEVEL=INFO\n"
    bad = f"APP_PORT = {port}s\nAPP_REGON={region}\n"
    files = {"start.py": loader, ".env.example": example, ".env": bad}
    v = (run_ok(["python3", "start.py"], f"starting on port {port} in {region} (log {level})", "start.py")
         + unchanged(files, ["start.py", ".env.example"]))
    return dict(objective=f"`python3 start.py` fails because .env is wrong. Fix .env so the app starts on port {port} "
                          f"in region {region} with log level {level} (see .env.example for the expected settings).",
                files=files, observe=TREE + "\n" + show(".env", ".env.example", "start.py") + "\n" + runshow("python3 start.py"),
                verify=v, reference=heredoc(".env", f"APP_PORT={port}\nAPP_REGION={region}\nLOG_LEVEL={level}\n"))


# ---------------------------------------------------------------- E7 local file shadows a stdlib module (L1)
def e_shadow(rng):
    shadow = pick(rng, ["random", "json", "statistics", "string"])
    use = {"random": ("import random\nrandom.seed(1)\nprint(sorted(random.sample(range(10), 3)))\n", None),
           "json": ("import json\nprint(json.dumps({'ok': True}))\n", '{"ok": true}'),
           "statistics": ("import statistics\nprint(statistics.mean([1, 2, 3, 4]))\n", "2.5"),
           "string": ("import string\nprint(string.ascii_lowercase[:5])\n", "abcde")}[shadow]
    helper = f"# my helper functions\ndef helper():\n    return {rng.randint(1, 99)}\n"
    newname = f"my_{shadow}_helpers.py"
    files = {f"{shadow}.py": helper, "app.py": use[0]}
    if use[1] is None:
        import random as _r
        _r.seed(1)
        expected = str(sorted(_r.sample(range(10), 3)))
    else:
        expected = use[1]
    v = (run_ok(["python3", "app.py"], expected, "app.py")
         + f"check(not os.path.exists({shadow + '.py'!r}), '{shadow}.py still shadows the standard library')\n"
         + f"check(os.path.exists({newname!r}) and read({newname!r}) == {helper!r}, 'keep the helper code as {newname}')\n")
    return dict(objective=f"`python3 app.py` crashes because the local file {shadow}.py shadows the standard library "
                          f"module `{shadow}`. Rename the local file to {newname} (keep its content) so app.py works.",
                files=files, observe=TREE + "\n" + show(f"{shadow}.py", "app.py") + "\n" + runshow("python3 app.py"),
                verify=v, reference=f"mv {shadow}.py {newname}\n")


# ---------------------------------------------------------------- E8 relative imports need `python -m` / package layout (L3)
def e_relative(rng):
    pkg = pick(rng, ["reporting", "ingest", "toolkit"])
    k = rng.randint(2, 9)
    files = {f"{pkg}/__init__.py": "", f"{pkg}/calc.py": f"def scale(x):\n    return x * {k}\n",
             f"{pkg}/cli.py": dedent(f"""
                 import sys
                 from .calc import scale

                 print("result:", scale(int(sys.argv[1])))
             """),
             "Makefile": f"run:\n\tpython3 {pkg}/cli.py $(N)\n",
             "run.sh": f"#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")\"\npython3 {pkg}/cli.py \"$1\"\n"}
    n = rng.randint(2, 20)
    v = (run_ok(["bash", "run.sh", str(n)], f"result: {n * k}", f"run.sh {n}")
         + run_ok(["bash", "run.sh", "1"], f"result: {k}", "run.sh 1")
         + unchanged(files, [f"{pkg}/calc.py", f"{pkg}/cli.py"]))
    good = f"#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")\"\npython3 -m {pkg}.cli \"$1\"\n"
    return dict(objective=f"`bash run.sh N` should print \"result:\" and N scaled by {pkg}.calc.scale, but fails with "
                          f"\"attempted relative import with no known parent package\". Fix run.sh; keep the package "
                          f"code (including its relative import) unchanged.",
                files=files, observe=TREE + "\n" + show("run.sh", f"{pkg}/cli.py") + "\n" + runshow(f"bash run.sh {n}"),
                verify=v, reference=heredoc("run.sh", good))


# ---------------------------------------------------------------- E9 wrong path arguments in a run script (L1)
def e_path_args(rng):
    data = [rng.randint(1, 50) for _ in range(rng.randint(3, 6))]
    files = {"tools/summarize.py": "import sys\nnums = [int(l) for l in open(sys.argv[1]) if l.strip()]\nprint('sum', sum(nums), 'count', len(nums))\n",
             "data/input.txt": "\n".join(map(str, data)) + "\n",
             "run.sh": "#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")\"\npython3 summarize.py input.txt\n"}
    v = (run_ok(["bash", "run.sh"], f"sum {sum(data)} count {len(data)}", "run.sh")
         + "rc, out, err = run(['bash', '-c', 'cd /tmp && bash \"$OLDPWD/run.sh\"'])\n"
         + f"check(rc == 0 and out.strip() == {f'sum {sum(data)} count {len(data)}'!r}, 'run.sh must work from any directory')\n"
         + unchanged(files, ["tools/summarize.py", "data/input.txt"]))
    good = "#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")\"\npython3 tools/summarize.py data/input.txt\n"
    return dict(objective="`bash run.sh` should summarize data/input.txt with tools/summarize.py but fails. Fix run.sh "
                          "(do not move files).",
                files=files, observe=TREE + "\n" + show("run.sh") + "\n" + runshow("bash run.sh"), verify=v,
                reference=heredoc("run.sh", good))


# ---------------------------------------------------------------- E10 plugin registry with bad module paths (L3)
def e_plugins(rng):
    names = pick(rng, ["csv", "markdown", "html", "xml", "yaml"], 3)
    files = {"app/__init__.py": "", "app/plugins/__init__.py": ""}
    for n in names:
        files[f"app/plugins/{n}_export.py"] = f"def export(rows):\n    return '{n}:' + ','.join(map(str, rows))\n"
    broken = names[rng.randrange(3)]
    reg_good = "\n".join(f"{n} = app.plugins.{n}_export" for n in names) + "\n"
    reg_bad = reg_good.replace(f"{broken} = app.plugins.{broken}_export", f"{broken} = plugins.{broken}")
    other = [n for n in names if n != broken][0]
    reg_bad = reg_bad.replace(f"{other} = app.plugins.{other}_export", f"{other} = app/plugins/{other}_export.py")
    loader = dedent("""
        import importlib, sys
        rows = [3, 1, 2]
        for line in open("plugins.ini"):
            if "=" not in line:
                continue
            name, path = (s.strip() for s in line.split("=", 1))
            try:
                mod = importlib.import_module(path)
            except Exception as e:
                sys.exit("cannot load plugin %s from %r: %s" % (name, path, e))
            print(mod.export(rows))
    """)
    files["plugins.ini"] = reg_bad
    files["main.py"] = loader
    exp = "\n".join(f"{n}:3,1,2" for n in names)
    v = (run_ok(["python3", "main.py"], exp, "main.py")
         + unchanged(files, ["main.py"] + [f"app/plugins/{n}_export.py" for n in names]))
    return dict(objective="`python3 main.py` loads export plugins listed in plugins.ini, but some entries point to the "
                          "wrong module paths. Fix plugins.ini so every plugin loads (do not change the plugin code or main.py).",
                files=files, observe=TREE + "\n" + show("plugins.ini", "main.py") + "\n" + runshow("python3 main.py"),
                verify=v, reference=heredoc("plugins.ini", reg_good))


TEMPLATES = [
    ("E1_import_path", 1, "train", e_import_path),
    ("E2_vendor_path", 1, "train", e_vendor_path),
    ("E3_constraints", 2, "train", e_constraints),
    ("E4_entry_script", 2, "train", e_run_script),
    ("E5_circular_import", 3, "train", e_circular),
    ("E6_dotenv", 2, "dev", e_dotenv),
    ("E7_stdlib_shadow", 1, "diag", e_shadow),
    ("E8_relative_import", 3, "diag", e_relative),
    ("E9_path_args", 1, "blind", e_path_args),
    ("E10_plugin_paths", 3, "blind", e_plugins),
]
