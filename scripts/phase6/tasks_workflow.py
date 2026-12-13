"""Category F: multi-step engineering workflows that combine code, git, SQLite and configuration."""
from __future__ import annotations

import json

from tasks_common import MODS, PEOPLE, WORDS, Reject, dedent, heredoc, pick, runshow, show
from tasks_git import OBS as GIT_OBS, commit, init, log_check
from tasks_sql import DUMP, host, ins, mkdb, py_sql

TREE = "echo '$ find . -type f | sort'; find . -type f -not -path './.git/*' | sort"


def clean():
    return "check(status() == '', 'working tree not clean (commit everything)')\n"


# ---------------------------------------------------------------- F1 fix a bug, test, commit (L2)
def f_fix_commit(rng):
    mod, fn = pick(rng, MODS), pick(rng, ["clamp_score", "bound", "limit_value"])
    lo, hi = 0, rng.choice([10, 100, 255])
    bad = f"def {fn}(x):\n    return max({lo}, min({hi - 1}, x))\n"
    good = f"def {fn}(x):\n    return max({lo}, min({hi}, x))\n"
    test = (f"from {mod} import {fn}\n\nassert {fn}(-5) == {lo}\nassert {fn}({hi}) == {hi}\nassert {fn}({hi + 7}) == {hi}\n"
            f"print('ok')\n")
    s = init() + commit({f"{mod}.py": bad, f"test_{mod}.py": test, "README.md": f"# {mod}\n"}, "initial import")
    msg = f"fix: {fn} upper bound"
    probe = f"import json, {mod}; print(json.dumps([{mod}.{fn}(x) for x in (-1, 0, 5, {hi - 1}, {hi}, {hi + 1}, 10**6)]))"
    exp = [max(lo, min(hi, x)) for x in (-1, 0, 5, hi - 1, hi, hi + 1, 10 ** 6)]
    v = (log_check("main", ["initial import", msg], "main (one new commit with the given message)")
         + f"check(git('show', 'HEAD:{mod}.py') + '\\n' == read({mod + '.py'!r}), 'fix not committed')\n"
         + f"check(pyjson({probe!r}) == {exp!r}, '{fn} still wrong')\n"
         + f"check(read({'test_' + mod + '.py'!r}) == {test!r}, 'test file must not change')\n" + clean())
    return dict(objective=f"`python3 test_{mod}.py` fails. Fix the bug in {mod}.py, make sure the test passes, and "
                          f"commit the fix on main with the message \"{msg}\".",
                files={}, setup=s, observe=GIT_OBS + "\n" + show(f"{mod}.py", f"test_{mod}.py") + "\n" + runshow(f"python3 test_{mod}.py"),
                verify=v, reference=heredoc(f"{mod}.py", good) + f"git commit -qam '{msg}'\n")


# ---------------------------------------------------------------- F2 write a migration file and commit it (L2)
def f_migration(rng):
    table = pick(rng, ["customers", "tickets", "devices", "projects", "invoices"])
    col, typ, default = pick(rng, [("status", "TEXT", "'active'"), ("priority", "INTEGER", "0"), ("region", "TEXT", "'eu'"), ("retries", "INTEGER", "3")])
    m1 = f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT NOT NULL);\n"
    s = init() + commit({"migrations/001_init.sql": m1, "migrate.py": dedent("""
        import glob, sqlite3, sys
        db = sqlite3.connect(sys.argv[1] if len(sys.argv) > 1 else "app.db")
        for path in sorted(glob.glob("migrations/*.sql")):
            db.executescript(open(path).read())
        db.commit()
        print("applied", len(sorted(glob.glob("migrations/*.sql"))), "migrations")
    """)}, "add migration runner")
    new = f"migrations/002_add_{col}.sql"
    ref_sql = f"ALTER TABLE {table} ADD COLUMN {col} {typ} NOT NULL DEFAULT {default};\n"
    v = (f"check(os.path.isfile({new!r}), 'missing {new}')\n"
         + "rc, out, err = run(['python3', 'migrate.py', '/tmp/t.db'])\ncheck(rc == 0, 'migrations fail: ' + err[-200:])\n"
         + f"cols = [(r[1], r[2].upper(), r[3]) for r in q('/tmp/t.db', 'pragma table_info({table})')]\n"
         + f"check(cols[:2] == [('id', 'INTEGER', 0), ('name', 'TEXT', 1)] and len(cols) == 3 and cols[2][0] == {col!r} and cols[2][1] == {typ!r} and cols[2][2] == 1, 'schema after migrations wrong: %s' % cols)\n"
         + f"P = sqlite3.connect('/tmp/t.db'); P.execute(\"insert into {table} (name) values ('x')\")\n"
         + f"check([list(r) for r in P.execute('select {col} from {table}')] == [[{default.strip(chr(39)) if typ == 'TEXT' else int(default)!r}]], 'default value wrong')\n"
         + log_check("main", ["add migration runner", f"add {col} to {table}"], "main")
         + f"check(git('show', '--format=', '--name-only', 'HEAD').split() == [{new!r}], 'the commit must add only the migration')\n"
         + "check(not os.path.exists('app.db') or 'app.db' not in git('ls-files').split(), 'do not commit a database')\n")
    return dict(objective=f"Add a migration {new} that adds a NOT NULL column `{col}` ({typ}, default {default}) to the "
                          f"`{table}` table, so `python3 migrate.py` applies 001 then 002. Commit only the new migration on "
                          f"main with the message \"add {col} to {table}\".",
                files={}, setup=s, observe=GIT_OBS + "\n" + TREE + "\n" + show("migrations/001_init.sql", "migrate.py"),
                verify=v, reference=heredoc(new, ref_sql) + f"git add {new}\ngit commit -qm 'add {col} to {table}'\n")


# ---------------------------------------------------------------- F3 fix config, run the tool, keep its report (L2)
def f_config_report(rng):
    items = {w: rng.randint(1, 40) for w in pick(rng, WORDS, 5)}
    thr = rng.randint(5, 30)
    cfg_good = {"input": "data/items.json", "threshold": thr, "output": "out/report.txt"}
    cfg_bad = json.dumps({"input": "data/item.json", "threshold": str(thr), "output": "out/report.txt"}, indent=2) + "\n"
    tool = dedent("""
        import json, os, sys
        cfg = json.load(open("config.json"))
        if not isinstance(cfg["threshold"], int):
            sys.exit("threshold must be an integer")
        items = json.load(open(cfg["input"]))
        lines = ["%s %d" % (k, v) for k, v in sorted(items.items()) if v >= cfg["threshold"]]
        os.makedirs(os.path.dirname(cfg["output"]), exist_ok=True)
        open(cfg["output"], "w").write("\\n".join(lines) + "\\n")
        print("wrote", len(lines), "lines")
    """)
    exp = "\n".join("%s %d" % (k, v) for k, v in sorted(items.items()) if v >= thr) + "\n"
    if exp == "\n":
        raise Reject("empty report")
    files = {"config.json": cfg_bad, "report.py": tool, "data/items.json": json.dumps(items) + "\n"}
    v = (f"check(read('out/report.txt') == {exp!r}, 'out/report.txt missing or wrong (run the tool after fixing the config)')\n"
         + f"check(pyjson('import json; print(json.dumps(json.load(open(\"config.json\"))))') == {cfg_good!r}, 'config.json wrong')\n"
         + f"check(read('report.py') == {tool!r}, 'report.py must not change')\n")
    return dict(objective="`python3 report.py` fails because of mistakes in config.json (the input file is "
                          "data/items.json, and the threshold must be a number). Fix config.json, then run the tool so "
                          "out/report.txt is produced.",
                files=files, observe=TREE + "\n" + show("config.json", "report.py") + "\n" + runshow("python3 report.py"),
                verify=v, reference=heredoc("config.json", json.dumps(cfg_good, indent=2) + "\n") + "python3 report.py\n")


# ---------------------------------------------------------------- F4 two failing tests: code bug + bad fixture (L3)
def f_code_and_fixture(rng):
    mod = pick(rng, MODS)
    prices = {w: rng.randint(2, 30) for w in pick(rng, WORDS, 4)}
    rate = rng.choice([5, 10, 20])
    src_bad = dedent(f"""
        import json


        def load_prices(path="fixtures/prices.json"):
            return json.load(open(path))


        def total(cart, prices):
            return sum(prices[k] for k in cart)


        def with_discount(amount, pct={rate}):
            return amount - amount * pct / 100
    """)
    src_good = src_bad.replace("return sum(prices[k] for k in cart)", "return sum(prices[k] * n for k, n in cart.items())")
    cart = {k: rng.randint(1, 3) for k in list(prices)[:3]}
    exp_total = sum(prices[k] * n for k, n in cart.items())
    key = list(prices)[3]
    bad_fixture = dict(prices)
    bad_fixture[key] = str(prices[key])
    test = dedent(f"""
        from {mod} import load_prices, total, with_discount

        prices = load_prices()
        assert all(isinstance(v, int) for v in prices.values()), "prices must be integers"
        assert total({cart!r}, prices) == {exp_total}
        assert with_discount(200) == {200 - 200 * rate / 100}
        print("ok")
    """)
    files = {f"{mod}.py": src_bad, "fixtures/prices.json": json.dumps(bad_fixture, indent=2) + "\n", "test_shop.py": test}
    probe = f"import json, {mod}; print(json.dumps([{mod}.total({{'zz': 4, 'yy': 1}}, {{'zz': 3, 'yy': 5, 'xx': 9}}), {mod}.total({{}}, {{}})]))"
    v = ("rc, out, err = run(['python3', 'test_shop.py'])\ncheck(rc == 0 and out.strip() == 'ok', 'tests fail: ' + (out + err)[-300:])\n"
         + f"check(pyjson({probe!r}) == [17, 0], 'total() is not correct in general (quantities)')\n"
         + f"check(pyjson('import json; print(json.dumps(json.load(open(\"fixtures/prices.json\"))))') == {prices!r}, 'fixture values wrong')\n"
         + f"check(read('test_shop.py') == {test!r}, 'test file must not change')\n")
    return dict(objective="`python3 test_shop.py` fails. There is a bug in the code (cart maps item -> quantity) and a "
                          "bad value in the fixture file. Fix both so the test passes; do not edit the test.",
                files=files, observe=TREE + "\n" + show(f"{mod}.py", "fixtures/prices.json", "test_shop.py") + "\n" + runshow("python3 test_shop.py"),
                verify=v, reference=heredoc(f"{mod}.py", src_good) + heredoc("fixtures/prices.json", json.dumps(prices, indent=2) + "\n"))


# ---------------------------------------------------------------- F5 backport a fix to a release branch, bump, tag (L3)
def f_backport(rng):
    major, minor = rng.randint(1, 3), rng.randint(0, 9)
    old_v, new_v = f"{major}.{minor}.0", f"{major}.{minor}.1"
    w = pick(rng, WORDS)
    s = init() + commit({"VERSION": old_v + "\n", f"{w}.py": "LIMIT = 10\n"}, f"release {old_v}")
    s += f"git branch release-{major}.{minor}\n"
    s += commit({"new_feature.py": "X = 1\n"}, "feat: new feature")
    fix = f"fix: {w} limit off by one"
    s += commit({f"{w}.py": "LIMIT = 11\n"}, fix)
    s += commit({"VERSION": f"{major}.{minor + 1}.0-dev\n"}, "start next development cycle")
    rel = f"release-{major}.{minor}"
    v = (log_check(rel, [f"release {old_v}", fix, f"bump version to {new_v}"], rel)
         + f"check(git('show', '{rel}:{w}.py') == 'LIMIT = 11', 'fix missing on {rel}')\n"
         + f"check(git('show', '{rel}:VERSION') == {new_v!r}, 'VERSION on {rel} must be {new_v}')\n"
         + f"check('new_feature.py' not in git('ls-tree', '--name-only', '{rel}').split(), 'feature must not reach {rel}')\n"
         + f"check(git('rev-parse', 'v{new_v}^{{commit}}') == git('rev-parse', '{rel}'), 'tag v{new_v} must point at the tip of {rel}')\n"
         + log_check("main", [f"release {old_v}", "feat: new feature", fix, "start next development cycle"], "main must be unchanged")
         + clean())
    ref = (f"git switch -q {rel}\ngit cherry-pick \"$(git log --format=%H --grep='^{fix}$' main)\" >/dev/null\n"
           f"echo {new_v} > VERSION\ngit commit -qam 'bump version to {new_v}'\ngit tag v{new_v}\n")
    return dict(objective=f"Backport the commit \"{fix}\" from main to the branch `{rel}` (nothing else from main), then "
                          f"on `{rel}` set VERSION to {new_v} in a commit with the message \"bump version to {new_v}\", and "
                          f"tag that commit `v{new_v}`. Do not change main.",
                files={}, setup=s, observe=GIT_OBS, verify=v, reference=ref)


# ---------------------------------------------------------------- F6 export a table to CSV and commit it (L2)
def f_export_csv(rng):
    rows = [(i + 1, p, rng.randint(1, 99)) for i, p in enumerate(pick(rng, PEOPLE, rng.randint(4, 7)))]
    thr = rng.randint(20, 60)
    setup_sql = "CREATE TABLE scores (id INTEGER PRIMARY KEY, name TEXT, score INTEGER);\n" + ins("scores", ["id", "name", "score"], rows)
    keep = sorted([r for r in rows if r[2] >= thr], key=lambda r: (-r[2], r[1]))
    if not keep:
        raise Reject("empty")
    csv = "name,score\n" + "".join(f"{r[1]},{r[2]}\n" for r in keep)
    s = init() + mkdb(setup_sql) + "echo app.db > .gitignore\n" + commit({"README.md": "# scores\n"}, "initial")
    v = (f"check(read('exports/top_scores.csv').replace('\\r\\n', '\\n') == {csv!r}, 'exports/top_scores.csv content wrong')\n"
         + f"check(git('show', 'HEAD:exports/top_scores.csv').replace('\\r\\n', '\\n') + '\\n' == {csv!r}, 'export not committed')\n"
         + "check(git('log', '-1', '--format=%s') == 'export top scores', 'commit message wrong')\n"
         + "check('app.db' not in git('ls-files').split(), 'do not commit the database')\n"
         + f"check([list(r) for r in q('app.db', 'select * from scores order by id')] == {[list(r) for r in rows]!r}, 'database must not change')\n"
         + clean())
    ref = ("mkdir -p exports\npython3 - <<'PYEOF'\nimport sqlite3\nc = sqlite3.connect('app.db')\n"
           f"rows = c.execute('select name, score from scores where score >= {thr} order by score desc, name').fetchall()\n"
           "open('exports/top_scores.csv', 'w').write('name,score\\n' + ''.join('%s,%d\\n' % r for r in rows))\nPYEOF\n"
           "git add exports/top_scores.csv\ngit commit -qm 'export top scores'\n")
    return dict(objective=f"Export the rows of the scores table in app.db with score >= {thr} to exports/top_scores.csv "
                          f"(header `name,score`, sorted by score descending, then name), and commit the CSV with the "
                          f"message \"export top scores\". Do not commit app.db.",
                files={}, setup=s, observe=GIT_OBS + "\n" + DUMP, verify=v, reference=ref)


# ---------------------------------------------------------------- F7 wrong import + missing config key, then tests (L2)
def f_import_config(rng):
    pkg = pick(rng, ["service", "backend", "worker"])
    greeting = pick(rng, ["hello", "welcome", "hi"])
    files = {f"{pkg}/__init__.py": "", f"{pkg}/greet.py": dedent("""
                 import json


                 def greeting(name, path="settings.json"):
                     cfg = json.load(open(path))
                     return "%s, %s!" % (cfg["greeting"].capitalize(), name)
             """),
             "settings.json": json.dumps({"language": "en"}, indent=2) + "\n",
             "test_greet.py": f"from {pkg}.greeting import greeting\n\nassert greeting('Ada') == '{greeting.capitalize()}, Ada!'\nprint('ok')\n"}
    v = ("rc, out, err = run(['python3', 'test_greet.py'])\ncheck(rc == 0 and out.strip() == 'ok', 'test fails: ' + (out + err)[-300:])\n"
         + f"check(pyjson('import json; print(json.dumps(json.load(open(\"settings.json\"))))') == {{'language': 'en', 'greeting': {greeting!r}}}, 'settings.json wrong')\n"
         + f"check(read('{pkg}/greet.py') == {files[pkg + '/greet.py']!r}, 'the package code is correct; do not change it')\n")
    ref = (f"sed -i 's/from {pkg}.greeting import/from {pkg}.greet import/' test_greet.py\n"
           + heredoc("settings.json", json.dumps({"language": "en", "greeting": greeting}, indent=2) + "\n"))
    return dict(objective=f"`python3 test_greet.py` fails: the test imports from the wrong module (the code is in "
                          f"{pkg}/greet.py) and settings.json lacks the `greeting` setting, which must be \"{greeting}\". "
                          f"Fix the import in the test and the settings (keep existing settings) so the test passes.",
                files=files, observe=TREE + "\n" + show("test_greet.py", f"{pkg}/greet.py", "settings.json") + "\n" + runshow("python3 test_greet.py"),
                verify=v, reference=ref)


# ---------------------------------------------------------------- F8 schema migration + code update (L3)
def f_schema_code(rng):
    rows = [(i + 1, p, f"{p}@example.com") for i, p in enumerate(pick(rng, PEOPLE, 5))]
    setup_sql = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, mail TEXT);\n" + ins("users", ["id", "name", "mail"], rows)
    code = dedent("""
        import sqlite3, sys
        db = sqlite3.connect("app.db")
        name = sys.argv[1]
        row = db.execute("select mail from users where name = ?", (name,)).fetchone()
        print(row[0] if row else "unknown")
    """)
    who = rows[rng.randrange(len(rows))][1]
    v = ("cols = [r[1] for r in q('app.db', 'pragma table_info(users)')]\n"
         "check(cols == ['id', 'name', 'email'], 'users columns must be id, name, email: %s' % cols)\n"
         + f"check([list(r) for r in q('app.db', 'select id, name, email from users order by id')] == {[list(r) for r in rows]!r}, 'user data changed')\n"
         + f"rc, out, err = run(['python3', 'lookup.py', {who!r}])\ncheck(rc == 0 and out.strip() == {who + '@example.com'!r}, 'lookup.py broken: ' + (out + err)[-200:])\n"
         + "rc, out, err = run(['python3', 'lookup.py', 'nobody'])\ncheck(rc == 0 and out.strip() == 'unknown', 'lookup.py must print unknown for missing users')\n"
         + "check('mail' not in read('lookup.py').replace('email', ''), 'lookup.py still uses the old column')\n")
    ref = py_sql("ALTER TABLE users RENAME COLUMN mail TO email;") + "sed -i 's/select mail from/select email from/' lookup.py\n"
    return dict(objective="Rename the column users.mail to email in app.db (keep all data) and update lookup.py so "
                          "`python3 lookup.py NAME` still prints the user's email (or \"unknown\").",
                files={"lookup.py": code}, setup=mkdb(setup_sql),
                observe=DUMP + "\n" + show("lookup.py") + "\n" + runshow(f"python3 lookup.py {who}"), verify=v, reference=ref)


# ---------------------------------------------------------------- F9 repair JSON input, rerun the loader (L2)
def f_json_reload(rng):
    items = [{"sku": f"S{100 + i}", "name": w, "qty": rng.randint(0, 50)} for i, w in enumerate(pick(rng, WORDS, rng.randint(3, 6)))]
    good = json.dumps(items, indent=2) + "\n"
    last = items[-1]
    bad = good.replace(f'"qty": {last["qty"]}\n  }}\n]', f'"qty": {last["qty"]},\n  }}\n]')
    if bad == good:
        raise Reject("no corruption")
    loader = dedent("""
        import json, sqlite3
        items = json.load(open("inventory.json"))
        db = sqlite3.connect("app.db")
        db.execute("delete from inventory")
        db.executemany("insert into inventory (sku, name, qty) values (:sku, :name, :qty)", items)
        db.commit()
        print("loaded", len(items), "items")
    """)
    setup_sql = "CREATE TABLE inventory (sku TEXT PRIMARY KEY, name TEXT, qty INTEGER);\n"
    exp = [[it["sku"], it["name"], it["qty"]] for it in sorted(items, key=lambda d: d["sku"])]
    v = (f"check([list(r) for r in q('app.db', 'select sku, name, qty from inventory order by sku')] == {exp!r}, 'app.db not loaded correctly (fix the JSON, then run load.py)')\n"
         + f"check(pyjson('import json; print(json.dumps(json.load(open(\"inventory.json\"))))') == {items!r}, 'inventory.json values must be kept')\n"
         + f"check(read('load.py') == {loader!r}, 'load.py must not change')\n")
    return dict(objective="`python3 load.py` should load inventory.json into app.db but fails on invalid JSON. Fix "
                          "inventory.json (keep every value), then load the data into the database.",
                files={"inventory.json": bad, "load.py": loader}, setup=mkdb(setup_sql),
                observe=TREE + "\n" + show("inventory.json", "load.py") + "\n" + runshow("python3 load.py"),
                verify=v, reference=heredoc("inventory.json", good) + "python3 load.py\n")


# ---------------------------------------------------------------- F10 branch from a tag, fix, commit, fast-forward (L3)
def f_tag_hotfix(rng):
    w = pick(rng, WORDS)
    tag = f"v{rng.randint(1, 4)}.{rng.randint(0, 9)}.0"
    s = init() + commit({"app.py": "def ratio(a, b):\n    return a / b\n", "README.md": "# app\n"}, "initial version")
    s += f"git tag {tag}\n"
    s += "git switch -q -c develop\n" + commit({f"{w}.py": "WIP = True\n"}, f"wip: {w}") + "git switch -q main\n"
    br = f"hotfix-{tag[1:].replace('.', '-')}"
    msg = "fix: ratio returns 0 when b is 0"
    good = "def ratio(a, b):\n    if b == 0:\n        return 0\n    return a / b\n"
    probe = "import json, app; print(json.dumps([app.ratio(1, 0), app.ratio(6, 3), app.ratio(0, 5)]))"
    v = (log_check(br, ["initial version", msg], br)
         + f"check(git('rev-parse', '{br}~1') == git('rev-parse', '{tag}^{{commit}}'), '{br} must start at {tag}')\n"
         + f"check(git('rev-parse', 'main') == git('rev-parse', '{br}'), 'main must be fast-forwarded to {br}')\n"
         + f"check(len(git('log', '-1', '--format=%P', 'main').split()) == 1, 'no merge commit: fast-forward only')\n"
         + "check(git('symbolic-ref', '--short', 'HEAD') == 'main', 'end on main')\n"
         + f"check(pyjson({probe!r}) == [0, 2.0, 0.0], 'ratio not fixed')\n"
         + log_check("develop", ["initial version", f"wip: {w}"], "develop unchanged") + clean())
    ref = (f"git switch -q -c {br} {tag}\n" + heredoc("app.py", good) + f"git commit -qam '{msg}'\n"
           f"git switch -q main\ngit merge -q --ff-only {br}\n")
    return dict(objective=f"Create a branch `{br}` from the tag `{tag}`, change ratio() in app.py to return 0 when b is 0, "
                          f"commit it with the message \"{msg}\", then fast-forward main to it (no merge commit) and "
                          f"finish on main. Do not touch develop.",
                files={}, setup=s, observe=GIT_OBS + "; echo; echo '$ git tag'; git tag\n" + show("app.py"), verify=v, reference=ref)


TEMPLATES = [
    ("F1_fix_commit", 2, "train", f_fix_commit),
    ("F2_migration_commit", 2, "train", f_migration),
    ("F3_config_report", 2, "train", f_config_report),
    ("F4_code_and_fixture", 3, "train", f_code_and_fixture),
    ("F5_backport_tag", 3, "train", f_backport),
    ("F6_export_csv_commit", 2, "dev", f_export_csv),
    ("F7_import_and_config", 2, "diag", f_import_config),
    ("F8_schema_and_code", 3, "diag", f_schema_code),
    ("F9_json_reload", 2, "blind", f_json_reload),
    ("F10_tag_hotfix", 3, "blind", f_tag_hotfix),
]
