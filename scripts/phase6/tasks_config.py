"""Category D: filesystem and configuration (JSON / TOML / YAML / INI) templates, verified by parsing."""
from __future__ import annotations

import json

from tasks_common import MODS, PEOPLE, WORDS, Reject, dedent, heredoc, pick, runshow, show

TREE = "echo '$ find . -type f | sort'; find . -type f -not -path './.git/*' | sort"


def load_json(path):
    code = f"import json; print(json.dumps(json.load(open({path!r}))))"
    return f"pyjson({code!r})"


# ---------------------------------------------------------------- D1 repair invalid JSON (L1)
def d_json_syntax(rng):
    name = pick(rng, MODS)
    data = {"name": name, "version": f"{rng.randint(0, 3)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
            "port": rng.randint(1024, 9999), "debug": rng.choice([True, False]),
            "features": pick(rng, WORDS, 3), "owner": pick(rng, PEOPLE)}
    good = json.dumps(data, indent=2) + "\n"
    kind = rng.randrange(3)
    if kind == 0:  # trailing comma
        bad = good.replace(f'"{data["features"][-1]}"\n', f'"{data["features"][-1]}",\n')
    elif kind == 1:  # missing comma between keys
        bad = good.replace(f'"port": {data["port"]},', f'"port": {data["port"]}')
    else:  # single quotes on a value
        bad = good.replace(f'"owner": "{data["owner"]}"', f"\"owner\": '{data['owner']}'")
    if bad == good:
        raise Reject("no corruption")
    v = (f"got = {load_json('config.json')}\ncheck(got == {data!r}, 'config.json must parse and keep every value')\n")
    return dict(objective="config.json is not valid JSON, so the app cannot start. Fix the syntax error without changing "
                          "any key or value.",
                files={"config.json": bad}, observe=show("config.json") + "\n" + runshow("python3 -m json.tool config.json"),
                verify=v, reference=heredoc("config.json", good))


# ---------------------------------------------------------------- D2 change a TOML setting (L1)
def d_toml_setting(rng):
    sect = pick(rng, ["server", "database", "cache", "worker"])
    key, old, new = pick(rng, [("port", 8000, rng.randint(8001, 9999)), ("timeout", 30, rng.randint(31, 120)),
                               ("max_connections", 10, rng.randint(11, 500)), ("retries", 3, rng.randint(4, 9))])
    other = pick(rng, ["logging", "metrics", "auth"])
    text = dedent(f"""
        title = "{pick(rng, MODS)}"

        [{sect}]
        host = "127.0.0.1"
        {key} = {old}

        [{other}]
        {key} = {old}
        enabled = true
    """)
    exp = {"title": text.split('"')[1], sect: {"host": "127.0.0.1", key: new}, other: {key: old, "enabled": True}}
    v = (f"got = pyjson('import json, tomllib; print(json.dumps(tomllib.load(open(\"settings.toml\", \"rb\"))))')\n"
         f"check(got == {exp!r}, 'settings.toml content wrong (only [{sect}] {key} may change, and it must be an integer)')\n")
    good = text.replace(f"[{sect}]\nhost = \"127.0.0.1\"\n{key} = {old}", f"[{sect}]\nhost = \"127.0.0.1\"\n{key} = {new}")
    return dict(objective=f"In settings.toml set `{key}` in the [{sect}] section to {new}. Do not change the "
                          f"`{key}` in any other section.",
                files={"settings.toml": text}, observe=show("settings.toml"), verify=v,
                reference=heredoc("settings.toml", good))


# ---------------------------------------------------------------- D3 make a version consistent across files (L2)
def d_version(rng):
    name = pick(rng, MODS)
    new = f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}"
    old = f"0.{rng.randint(1, 9)}.{rng.randint(0, 9)}"
    files = {
        "package.json": json.dumps({"name": name, "version": old, "private": True}, indent=2) + "\n",
        "pyproject.toml": f'[project]\nname = "{name}"\nversion = "{old}"\nrequires-python = ">=3.10"\n',
        f"{name}/__init__.py": f'__version__ = "{old}"\n',
        "CHANGELOG.md": f"# Changelog\n\n## {new}\n- {pick(rng, WORDS)} improvements\n\n## {old}\n- first release\n",
    }
    v = (f"check({load_json('package.json')} == {{'name': {name!r}, 'version': {new!r}, 'private': True}}, 'package.json version wrong')\n"
         f"t = pyjson('import json, tomllib; print(json.dumps(tomllib.load(open(\"pyproject.toml\", \"rb\"))))')\n"
         f"check(t == {{'project': {{'name': {name!r}, 'version': {new!r}, 'requires-python': '>=3.10'}}}}, 'pyproject.toml version wrong')\n"
         f"check(pyjson('import json, {name}; print(json.dumps({name}.__version__))') == {new!r}, '{name}.__version__ wrong')\n"
         f"check(read('CHANGELOG.md') == {files['CHANGELOG.md']!r}, 'CHANGELOG.md must not change')\n")
    ref = f"sed -i 's/{old}/{new}/' package.json pyproject.toml {name}/__init__.py\n"
    return dict(objective=f"The CHANGELOG announces version {new}, but the version in the project metadata files and "
                          f"in the package is still the old one. Update every place that declares the project version to {new}.",
                files=files, observe=TREE + "\n" + show(*files), verify=v, reference=ref)


# ---------------------------------------------------------------- D4 move files by pattern (L2)
def d_move_logs(rng):
    dirs = pick(rng, ["app", "worker", "api", "jobs"], 2)
    files = {}
    logs, keep = [], []
    for d in dirs:
        for i in range(rng.randint(2, 3)):
            p = f"{d}/{pick(rng, WORDS)}_{i}.log"
            files[p] = f"log line {rng.randint(1, 999)}\n"
            logs.append(p)
        p = f"{d}/main.py"
        files[p] = "print('hi')\n"
        keep.append(p)
    files["notes.txt"] = "not a log\n"
    keep.append("notes.txt")
    files["app.log.bak"] = "backup, not a .log file\n"
    keep.append("app.log.bak")
    expected = {f"logs/{p.replace('/', '_')}": files[p] for p in logs}
    v = ("found = sorted(os.path.join(r, f)[2:] for r, ds, fs in os.walk('.') for f in fs)\n"
         f"want = sorted({sorted(list(expected) + keep)!r})\n"
         "check(found == want, 'files are not where they should be: %s' % found)\n"
         f"for p, c in {expected!r}.items():\n    check(read(p) == c, p + ' content changed')\n"
         f"for p in {keep!r}:\n    check(read(p) == {files!r}[p], p + ' changed')\n")
    ref = "mkdir -p logs\n" + "".join(f"mv {p} logs/{p.replace('/', '_')}\n" for p in logs)
    return dict(objective="Collect every *.log file into a new top-level logs/ directory. Name each moved file after its "
                          "original path with '/' replaced by '_' (e.g. app/x.log -> logs/app_x.log). Other files must "
                          "stay where they are; do not leave copies behind.",
                files=files, observe=TREE, verify=v, reference=ref)


# ---------------------------------------------------------------- D5 YAML config + override merge (L3)
def d_yaml_override(rng):
    svc = pick(rng, MODS)
    base = {"service": svc, "replicas": rng.randint(1, 3), "env": {"LOG_LEVEL": "info", "REGION": pick(rng, ["eu", "us", "ap"])},
            "ports": [8080]}
    reps = rng.randint(4, 9)
    level = pick(rng, ["debug", "warning"])
    exp = {"service": svc, "replicas": reps, "env": {"LOG_LEVEL": level, "REGION": base["env"]["REGION"]}, "ports": [8080]}
    import yaml as _y  # host side, our own reference data
    base_txt = _y.safe_dump(base, sort_keys=False)
    over_txt = dedent(f"""
        # production overrides
        replicas: {reps}
        env:
        LOG_LEVEL: {level}
    """)
    good_over = f"# production overrides\nreplicas: {reps}\nenv:\n  LOG_LEVEL: {level}\n"
    render = dedent("""
        import json, sys, yaml


        def merge(a, b):
            out = dict(a)
            for k, v in b.items():
                out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
            return out


        base = yaml.safe_load(open("base.yaml"))
        over = yaml.safe_load(open("production.yaml"))
        if not isinstance(over, dict) or not isinstance(over.get("env"), dict):
            sys.exit("production.yaml: 'env' must be a mapping")
        print(json.dumps(merge(base, over), sort_keys=True))
    """)
    v = (f"rc, out, err = run(['python3', 'render.py'])\ncheck(rc == 0, 'render.py fails: ' + (out + err)[-200:])\n"
         f"check(json.loads(out) == {exp!r}, 'merged config wrong')\n"
         f"check(pyjson('import json, yaml; print(json.dumps(yaml.safe_load(open(\"base.yaml\"))))') == {base!r}, 'base.yaml must not change')\n"
         "check(read('render.py') == " + repr(render) + ", 'render.py must not change')\n")
    return dict(objective=f"`python3 render.py` should print the production config: base.yaml merged with production.yaml. "
                          f"production.yaml is meant to set replicas to {reps} and env.LOG_LEVEL to {level}, keeping "
                          f"env.REGION from base, but it is broken. Fix production.yaml only.",
                files={"base.yaml": base_txt, "production.yaml": over_txt, "render.py": render},
                observe=show("base.yaml", "production.yaml", "render.py") + "\n" + runshow("python3 render.py"),
                verify=v, reference=heredoc("production.yaml", good_over))


# ---------------------------------------------------------------- D6 YAML indentation + missing required key (L2)
def d_yaml_fix(rng):
    name = pick(rng, MODS)
    db = pick(rng, ["orders", "users", "events"])
    port = rng.randint(5400, 5499)
    bad = dedent(f"""
        app:
          name: {name}
          workers: {rng.randint(2, 8)}
        database:
          host: localhost
            port: {port}
          user: {pick(rng, PEOPLE)}
    """)
    lines = bad.splitlines()
    good = "\n".join(l.replace("    port:", "  port:") for l in lines) + f"\n  name: {db}\n"
    check_py = dedent("""
        import sys, yaml
        cfg = yaml.safe_load(open("app.yaml"))
        missing = [k for k in ("host", "port", "user", "name") if k not in (cfg.get("database") or {})]
        if missing:
            sys.exit("database is missing: " + ", ".join(missing))
        print("config ok")
    """)
    import yaml as _y
    exp = _y.safe_load(good)
    v = (f"got = pyjson('import json, yaml; print(json.dumps(yaml.safe_load(open(\"app.yaml\"))))')\n"
         f"check(got == {exp!r}, 'app.yaml content wrong')\n"
         "rc, out, err = run(['python3', 'check_config.py'])\ncheck(rc == 0 and out.strip() == 'config ok', 'check_config.py fails')\n")
    return dict(objective=f"app.yaml does not load, and the database section also lacks the required key `name`, which "
                          f"must be `{db}`. Fix app.yaml so `python3 check_config.py` prints \"config ok\"; keep all "
                          f"existing values.",
                files={"app.yaml": bad, "check_config.py": check_py},
                observe=show("app.yaml", "check_config.py") + "\n" + runshow("python3 check_config.py"),
                verify=v, reference=heredoc("app.yaml", good))


# ---------------------------------------------------------------- D7 rename a JSON key everywhere (L1)
def d_rename_key(rng):
    old, new = pick(rng, [("colour", "color"), ("usr", "user"), ("addr", "address"), ("ttl", "ttl_seconds"), ("qty", "quantity")])
    items = [{"id": i + 1, old: rng.randint(1, 99) if old in ("ttl", "qty") else pick(rng, WORDS), "tag": pick(rng, WORDS)}
             for i in range(rng.randint(3, 5))]
    data = {"version": 2, "items": items}
    exp = {"version": 2, "items": [{("id" if k == "id" else new if k == old else k): v for k, v in it.items()} for it in items]}
    v = (f"got = {load_json('data.json')}\ncheck(got == {exp!r}, 'data.json wrong: rename {old} to {new} in every item, keep values')\n")
    ref = ("python3 - <<'PYEOF'\nimport json\nd = json.load(open('data.json'))\n"
           f"d['items'] = [{{({new!r} if k == {old!r} else k): v for k, v in it.items()}} for it in d['items']]\n"
           "json.dump(d, open('data.json', 'w'), indent=2)\nPYEOF\n")
    return dict(objective=f"In data.json rename the key `{old}` to `{new}` in every item. Keep all values and other keys.",
                files={"data.json": json.dumps(data, indent=2) + "\n"}, observe=show("data.json"), verify=v, reference=ref)


# ---------------------------------------------------------------- D8 one setting consistent across three formats (L3)
def d_consistent(rng):
    key = pick(rng, ["timeout", "max_retries", "pool_size"])
    want = rng.randint(11, 99)
    old = [rng.randint(1, 10) for _ in range(3)]
    svc = pick(rng, MODS)
    jsn = {"service": svc, key: old[0], "debug": False}
    toml = f'[service]\nname = "{svc}"\n{key} = {old[1]}\n'
    yml = f"service: {svc}\nlimits:\n  {key}: {old[2]}\n  burst: 5\n"
    spec = f"`{key}` must be {want} (an integer) in config/app.json (top level), config/app.toml ([service]) and config/app.yaml (under limits)"
    v = (f"check({load_json('config/app.json')} == {{'service': {svc!r}, {key!r}: {want}, 'debug': False}}, 'app.json wrong')\n"
         f"t = pyjson('import json, tomllib; print(json.dumps(tomllib.load(open(\"config/app.toml\", \"rb\"))))')\n"
         f"check(t == {{'service': {{'name': {svc!r}, {key!r}: {want}}}}}, 'app.toml wrong')\n"
         f"y = pyjson('import json, yaml; print(json.dumps(yaml.safe_load(open(\"config/app.yaml\"))))')\n"
         f"check(y == {{'service': {svc!r}, 'limits': {{{key!r}: {want}, 'burst': 5}}}}, 'app.yaml wrong')\n")
    ref = (f"sed -i 's/\"{key}\": {old[0]}/\"{key}\": {want}/' config/app.json\n"
           f"sed -i 's/^{key} = {old[1]}$/{key} = {want}/' config/app.toml\n"
           f"sed -i 's/^  {key}: {old[2]}$/  {key}: {want}/' config/app.yaml\n")
    return dict(objective=f"The three config files disagree. Set {spec}. Change nothing else.",
                files={"config/app.json": json.dumps(jsn, indent=2) + "\n", "config/app.toml": toml, "config/app.yaml": yml},
                observe=TREE + "\n" + show("config/app.json", "config/app.toml", "config/app.yaml"), verify=v, reference=ref)


# ---------------------------------------------------------------- D9 wrong value types in TOML (L1)
def d_toml_types(rng):
    port, workers = rng.randint(1024, 9999), rng.randint(2, 16)
    debug = rng.choice([True, False])
    ratio = rng.choice([0.25, 0.5, 0.75])
    bad = (f'[server]\nhost = "0.0.0.0"\nport = "{port}"\nworkers = "{workers}"\ndebug = "{str(debug).lower()}"\n'
           f'sample_ratio = "{ratio}"\n')
    good = f'[server]\nhost = "0.0.0.0"\nport = {port}\nworkers = {workers}\ndebug = {str(debug).lower()}\nsample_ratio = {ratio}\n'
    loader = dedent("""
        import tomllib
        cfg = tomllib.load(open("server.toml", "rb"))["server"]
        types = {"host": str, "port": int, "workers": int, "debug": bool, "sample_ratio": float}
        bad = [k for k, t in types.items() if type(cfg.get(k)) is not t]
        print("bad types: " + ", ".join(bad) if bad else "ok")
    """)
    v = (f"t = pyjson('import json, tomllib; print(json.dumps(tomllib.load(open(\"server.toml\", \"rb\"))))')\n"
         f"check(t == {{'server': {{'host': '0.0.0.0', 'port': {port}, 'workers': {workers}, 'debug': {debug}, 'sample_ratio': {ratio}}}}}, 'values or types wrong')\n"
         f"tys = pyjson('import json, tomllib; c = tomllib.load(open(\"server.toml\", \"rb\"))[\"server\"]; print(json.dumps([type(c[k]).__name__ for k in (\"port\", \"workers\", \"debug\", \"sample_ratio\")]))')\n"
         "check(tys == ['int', 'int', 'bool', 'float'], 'types wrong: %s' % tys)\n")
    return dict(objective="server.toml stores numbers and booleans as strings, so `python3 check_types.py` reports bad "
                          "types. Give every setting its proper TOML type (keep the values).",
                files={"server.toml": bad, "check_types.py": loader},
                observe=show("server.toml", "check_types.py") + "\n" + runshow("python3 check_types.py"),
                verify=v, reference=heredoc("server.toml", good))


# ---------------------------------------------------------------- D10 split one config into per-service files (L3)
def d_split_config(rng):
    svcs = pick(rng, ["api", "worker", "web", "scheduler", "gateway"], rng.randint(2, 3))
    data = {"shared": {"region": pick(rng, ["eu", "us"])},
            "services": {s: {"port": rng.randint(3000, 9000), "replicas": rng.randint(1, 5)} for s in svcs}}
    exp = {s: dict(data["services"][s], region=data["shared"]["region"]) for s in svcs}
    v = ("found = sorted(os.listdir('services')) if os.path.isdir('services') else []\n"
         f"check(found == {sorted(f'{s}.json' for s in svcs)!r}, 'services/ must contain exactly one <name>.json per service')\n"
         f"for s, e in {exp!r}.items():\n    check(pyjson('import json; print(json.dumps(json.load(open(\"services/%s.json\"))))' % s) == e, s + '.json content wrong')\n"
         f"check({load_json('all.json')} == {data!r}, 'all.json must stay unchanged')\n")
    ref = ("python3 - <<'PYEOF'\nimport json, os\nd = json.load(open('all.json'))\nos.makedirs('services', exist_ok=True)\n"
           "for s, c in d['services'].items():\n    json.dump(dict(c, region=d['shared']['region']), open('services/%s.json' % s, 'w'), indent=2)\nPYEOF\n")
    return dict(objective="Split all.json into one file per service: services/<name>.json containing that service's "
                          "settings plus the shared `region`. Keep all.json unchanged.",
                files={"all.json": json.dumps(data, indent=2) + "\n"}, observe=TREE + "\n" + show("all.json"), verify=v, reference=ref)


TEMPLATES = [
    ("D1_json_syntax", 1, "train", d_json_syntax),
    ("D2_toml_setting", 1, "train", d_toml_setting),
    ("D3_version_sync", 2, "train", d_version),
    ("D4_move_logs", 2, "train", d_move_logs),
    ("D5_yaml_override", 3, "train", d_yaml_override),
    ("D6_yaml_fix", 2, "dev", d_yaml_fix),
    ("D7_rename_key", 1, "diag", d_rename_key),
    ("D8_consistent_settings", 3, "diag", d_consistent),
    ("D9_toml_types", 1, "blind", d_toml_types),
    ("D10_split_config", 3, "blind", d_split_config),
]
