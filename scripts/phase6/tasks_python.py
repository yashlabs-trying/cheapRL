"""Category A: Python engineering templates. Each template is a distinct problem structure; splits never share one."""
from __future__ import annotations

from tasks_common import (MODS, WORDS, dedent, heredoc, host_results, pick, runshow, show, verify_calls)

# ---------------------------------------------------------------- single-function bug variants
# Each variant: names (function-name pool), params, good/bad bodies ({f} = function name), desc (the spec the agent
# gets), visible (args in the visible test, at least one failing on bad), hidden (verifier-only args).
OFF_BY_ONE = [
    dict(names=["sum_to", "total_upto", "running_total"], params="n",
         good="return sum(range(1, n + 1))", bad="return sum(range(1, n))",
         desc="should return 1 + 2 + ... + n (0 for n <= 0)", visible=[[3], [1]], hidden=[[0], [1], [5], [10], [-2]]),
    dict(names=["count_between", "count_in_range", "how_many_within"], params="xs, lo, hi",
         good="return sum(1 for x in xs if lo <= x <= hi)", bad="return sum(1 for x in xs if lo <= x < hi)",
         desc="should count the items x with lo <= x <= hi (both bounds inclusive)",
         visible=[[[1, 2, 3, 4], 2, 4]], hidden=[[[], 0, 1], [[5, 5, 5], 5, 5], [[1, 9, 3, 7], 3, 7], [[-1, 0, 1], -1, 0]]),
    dict(names=["last_n", "tail_items", "take_last"], params="xs, n",
         good="return xs[-n:] if n > 0 else []", bad="return xs[-n - 1:] if n > 0 else []",
         desc="should return the last n items of the list (an empty list when n <= 0)",
         visible=[[[1, 2, 3, 4], 2]], hidden=[[[1, 2, 3], 1], [[1, 2, 3], 3], [[7, 8], 0], [["a", "b", "c", "d"], 2]]),
    dict(names=["is_adult", "can_vote", "of_age"], params="age",
         good="return age >= 18", bad="return age > 18",
         desc="should return True when age is 18 or more", visible=[[18], [30]], hidden=[[17], [18], [19], [0], [65]]),
    dict(names=["page_count", "pages_needed", "num_pages"], params="total, per_page",
         good="return (total + per_page - 1) // per_page if total > 0 else 0", bad="return total // per_page",
         desc="should return how many pages of size per_page are needed to show total items (0 items -> 0 pages)",
         visible=[[10, 3]], hidden=[[0, 5], [9, 3], [10, 3], [1, 10], [21, 7], [22, 7]]),
    dict(names=["index_of_max", "argmax", "pos_of_largest"], params="xs",
         good="best = 0\n    for i, x in enumerate(xs):\n        if x > xs[best]:\n            best = i\n    return best",
         bad="best = 0\n    for i, x in enumerate(xs):\n        if x >= xs[best]:\n            best = i\n    return best",
         desc="should return the index of the largest item; on ties, the FIRST occurrence", visible=[[[3, 9, 9, 1]]],
         hidden=[[[1]], [[2, 2, 2]], [[1, 5, 3, 5]], [[-3, -1, -1, -7]]]),
]

EXCEPTIONS = [
    dict(names=["parse_port", "to_port", "read_port"], params="text",
         good="value = int(text)\n    if not 1 <= value <= 65535:\n        raise ValueError('port out of range')\n    return value",
         bad="try:\n        value = int(text)\n    except ValueError:\n        return None\n    return value",
         desc="should return the port as an int, and raise ValueError for non-integer text or values outside 1..65535",
         visible=[["8080"], ["abc"]], hidden=[["1"], ["65535"], ["0"], ["70000"], ["x1"], ["443"], ["-5"]]),
    dict(names=["parse_percent", "to_percent", "read_percent"], params="text",
         good="value = float(text.rstrip('%'))\n    if not 0 <= value <= 100:\n        raise ValueError('percent out of range')\n    return value",
         bad="try:\n        return float(text.rstrip('%'))\n    except Exception:\n        return 0.0",
         desc="should parse text like '42' or '42%' to a float, and raise ValueError for invalid text or values outside 0..100",
         visible=[["42%"], ["bad"]], hidden=[["0"], ["100%"], ["12.5"], ["101"], ["-1%"], ["n/a"]]),
    dict(names=["parse_quantity", "to_quantity", "read_qty"], params="text",
         good="value = int(text)\n    if value <= 0:\n        raise ValueError('quantity must be positive')\n    return value",
         bad="value = int(text)\n    return abs(value)",
         desc="should return a positive int, and raise ValueError for non-integer text, zero or negative values",
         visible=[["3"], ["-2"]], hidden=[["1"], ["250"], ["0"], ["-7"], ["2.5"], ["ten"]]),
    dict(names=["safe_ratio", "ratio_of", "share"], params="part, whole",
         good="if whole == 0:\n        raise ZeroDivisionError('whole must not be zero')\n    return part / whole",
         bad="try:\n        return part / whole\n    except ZeroDivisionError:\n        return 0",
         desc="should return part / whole and raise ZeroDivisionError when whole is 0 (callers rely on the exception)",
         visible=[[1, 4], [1, 0]], hidden=[[3, 4], [0, 5], [2, 0], [-1, 2], [0, 0]]),
]

TRANSFORM = [
    dict(names=["group_by", "bucket_by", "index_by_key"], params="records, key",
         good="out = {}\n    for r in records:\n        out.setdefault(r[key], []).append(r)\n    return out",
         bad="out = {}\n    for r in records:\n        out[r[key]] = [r]\n    return out",
         desc="should return a dict mapping each value of record[key] to the list of ALL records with that value, in input order",
         visible=[[[{"t": "a", "v": 1}, {"t": "a", "v": 2}], "t"]],
         hidden=[[[], "k"], [[{"k": 1}, {"k": 2}, {"k": 1}], "k"], [[{"c": "x", "n": 1}, {"c": "y", "n": 2}, {"c": "x", "n": 3}, {"c": "x", "n": 4}], "c"]]),
    dict(names=["dedupe", "unique_in_order", "distinct"], params="items",
         good="seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
         bad="return sorted(set(items))",
         desc="should remove duplicates while keeping the FIRST occurrence order of the input",
         visible=[[["b", "a", "b"]]], hidden=[[[]], [[3, 1, 3, 2, 1]], [["z", "y", "z", "x"]], [[5]]]),
    dict(names=["invert", "reverse_map", "invert_index"], params="mapping",
         good="out = {}\n    for k, v in mapping.items():\n        out.setdefault(v, []).append(k)\n    return out",
         bad="return {v: [k] for k, v in mapping.items()}",
         desc="should map each value to the list of ALL keys that had it (keys in input order)",
         visible=[[{"a": 1, "b": 1}]], hidden=[[{}], [{"x": "p", "y": "q", "z": "p"}], [{"k1": 0, "k2": 0, "k3": 0}]]),
    dict(names=["merge_counts", "add_counts", "combine_tallies"], params="a, b",
         good="out = dict(a)\n    for k, v in b.items():\n        out[k] = out.get(k, 0) + v\n    return out",
         bad="out = dict(a)\n    out.update(b)\n    return out",
         desc="should return a new dict where each key's count is the SUM of its counts in a and b",
         visible=[[{"x": 1}, {"x": 2}]], hidden=[[{}, {}], [{"a": 1, "b": 2}, {"b": 3, "c": 4}], [{"q": 5}, {}], [{}, {"r": 1}]]),
    dict(names=["flatten", "flatten_once", "concat_lists"], params="nested",
         good="out = []\n    for part in nested:\n        out.extend(part)\n    return out",
         bad="out = []\n    for part in nested:\n        out.append(part[0])\n    return out",
         desc="should concatenate a list of lists into one list, keeping order",
         visible=[[[[1, 2], [3]]]], hidden=[[[]], [[[], [1], []]], [[["a", "b"], ["c", "d", "e"]]]]),
]

EDGE = [
    dict(names=["average", "mean_of", "avg"], params="xs",
         good="if not xs:\n        return 0.0\n    return sum(xs) / len(xs)", bad="return sum(xs) / len(xs)",
         desc="should return the arithmetic mean, and 0.0 for an empty list", visible=[[[2, 4]], [[]]],
         hidden=[[[]], [[5]], [[1, 2, 3, 4]], [[-2, 2]]]),
    dict(names=["first_word", "head_word", "lead_word"], params="text",
         good="parts = text.split()\n    return parts[0] if parts else ''", bad="return text.split()[0]",
         desc="should return the first whitespace-separated word, and '' for empty or blank text",
         visible=[["hello world"], [""]], hidden=[[""], ["   "], ["one"], ["  two words "]]),
    dict(names=["max_gap", "largest_step", "biggest_jump"], params="xs",
         good="if len(xs) < 2:\n        return 0\n    return max(abs(b - a) for a, b in zip(xs, xs[1:]))",
         bad="return max(abs(b - a) for a, b in zip(xs, xs[1:]))",
         desc="should return the largest absolute difference between neighbours, and 0 when there are fewer than 2 items",
         visible=[[[1, 5, 2]], [[7]]], hidden=[[[]], [[3]], [[1, 4]], [[10, 2, 8, 1]]]),
    dict(names=["normalize", "scale_to_one", "unit_scale"], params="xs",
         good="total = sum(xs)\n    if total == 0:\n        return [0.0 for _ in xs]\n    return [x / total for x in xs]",
         bad="total = sum(xs)\n    return [x / total for x in xs]",
         desc="should divide every item by the total so they sum to 1; when the total is 0 return a list of 0.0 of the same length",
         visible=[[[1, 3]], [[0, 0]]], hidden=[[[]], [[0, 0, 0]], [[2, 2]], [[1, 1, 2]]]),
]

FORMATTING = [
    dict(names=["format_price", "money", "as_dollars"], params="cents",
         good="return '$%d.%02d' % (cents // 100, cents % 100)", bad="return '$%d.%d' % (cents // 100, cents % 100)",
         desc="should format an integer number of cents like '$12.05' (always two decimals)", visible=[[1205]],
         hidden=[[0], [5], [100], [1999], [123456]]),
    dict(names=["format_duration", "clock", "mmss"], params="seconds",
         good="return '%02d:%02d' % (seconds // 60, seconds % 60)", bad="return '%d:%d' % (seconds // 60, seconds % 60)",
         desc="should format seconds as zero-padded MM:SS, e.g. 65 -> '01:05'", visible=[[65]],
         hidden=[[0], [9], [60], [599], [3599]]),
    dict(names=["pad_id", "ticket_id", "make_code"], params="n",
         good="return 'ID-%04d' % n", bad="return 'ID-%d' % n",
         desc="should return 'ID-' followed by n zero-padded to 4 digits, e.g. 42 -> 'ID-0042'", visible=[[42]],
         hidden=[[0], [7], [1234], [99999]]),
    dict(names=["title_case", "headline", "capitalize_words"], params="text",
         good="return ' '.join(w[:1].upper() + w[1:].lower() for w in text.split(' '))",
         bad="return text.capitalize()",
         desc="should capitalize the first letter of every space-separated word and lowercase the rest",
         visible=[["hello big world"]], hidden=[[""], ["a"], ["mIxEd CaSe"], ["one  two"]]),
]

BOOLEAN = [
    dict(names=["can_checkout", "may_checkout", "checkout_allowed"], params="logged_in, cart_items, banned",
         good="return logged_in and cart_items > 0 and not banned", bad="return logged_in or cart_items > 0 and not banned",
         desc="should return True only if the user is logged in, has at least one cart item, and is not banned",
         visible=[[False, 3, False]], hidden=[[True, 1, False], [True, 0, False], [False, 2, False], [True, 2, True], [False, 0, True]]),
    dict(names=["is_weekend", "weekend_day", "off_day"], params="day",
         good="return day in ('sat', 'sun')", bad="return day not in ('mon', 'tue', 'wed', 'thu')",
         desc="should return True only for 'sat' and 'sun'", visible=[["fri"]],
         hidden=[["sat"], ["sun"], ["mon"], ["fri"], ["xyz"]]),
    dict(names=["should_retry", "retryable", "want_retry"], params="status, attempts, max_attempts",
         good="return status >= 500 and attempts < max_attempts", bad="return status >= 500 or attempts < max_attempts",
         desc="should retry only server errors (status >= 500) while attempts < max_attempts",
         visible=[[404, 0, 3]], hidden=[[500, 0, 3], [503, 3, 3], [404, 1, 3], [200, 0, 1], [502, 2, 3]]),
    dict(names=["in_window", "within_hours", "open_now"], params="hour, start, end",
         good="return start <= hour < end if start <= end else (hour >= start or hour < end)",
         bad="return start <= hour < end",
         desc="should return True if hour is in [start, end); windows may wrap past midnight (e.g. start=22, end=6)",
         visible=[[23, 22, 6]], hidden=[[9, 9, 17], [17, 9, 17], [2, 22, 6], [12, 22, 6], [22, 22, 6]]),
]

DISTRACTORS = [
    ("clamp", "x, lo, hi", "return max(lo, min(hi, x))", [[5, 0, 3], [-1, 0, 3], [2, 0, 3]]),
    ("slug", "text", "return '-'.join(text.lower().split())", [["Hello World"], ["  A  b "]]),
    ("is_even", "n", "return n % 2 == 0", [[2], [7], [0]]),
    ("double_all", "xs", "return [2 * x for x in xs]", [[[1, 2]], [[]]]),
]


def func_src(fn, v, body):
    return f"def {fn}({v['params']}):\n    " + body.replace("{f}", fn) + "\n"


def single_function(rng, variants, level_note=""):
    v = pick(rng, variants)
    fn, mod = pick(rng, v["names"]), pick(rng, MODS)
    dis = pick(rng, DISTRACTORS, 2)
    parts_good = [func_src(fn, v, v["good"])] + [f"def {d[0]}({d[1]}):\n    {d[2]}\n" for d in dis]
    parts_bad = [func_src(fn, v, v["bad"])] + parts_good[1:]
    order = list(range(len(parts_good)))
    rng.shuffle(order)
    good = "\n\n".join(parts_good[i] for i in order)
    bad = "\n\n".join(parts_bad[i] for i in order)
    vis_exp = host_results(good, fn, v["visible"])
    tests = [f"from {mod} import {fn}", "", "", "def run():"]
    for a, e in zip(v["visible"], vis_exp):
        call = f"{fn}({', '.join(map(repr, a))})"
        if "ok" in e:
            tests.append(f"    assert {call} == {e['ok']!r}, {call!r}")
        else:
            tests += [f"    try:", f"        {call}", f"    except {e['exc']}:", "        pass", "    else:",
                      f"        raise AssertionError('expected {e['exc']} from ' + {call!r})"]
    tests += ["    print('all tests passed')", "", "", "if __name__ == '__main__':", "    run()"]
    files = {f"{mod}.py": bad, f"test_{mod}.py": "\n".join(tests) + "\n"}
    hid_exp = host_results(good, fn, v["hidden"])
    verify = verify_calls(mod, fn, v["hidden"], hid_exp)
    for d in dis:
        verify += verify_calls(mod, d[0], d[3], host_results(good, d[0], d[3]))
    return dict(objective=f"The function `{fn}` in `{mod}.py` {v['desc']}. `python3 test_{mod}.py` fails. "
                          f"Fix the bug in `{mod}.py` without changing the test file.",
                files=files, observe=show(f"{mod}.py", f"test_{mod}.py") + "\n" + runshow(f"python3 test_{mod}.py"),
                verify=verify, reference=heredoc(f"{mod}.py", good))


def a_offbyone(rng): return single_function(rng, OFF_BY_ONE)
def a_exceptions(rng): return single_function(rng, EXCEPTIONS)
def a_transform(rng): return single_function(rng, TRANSFORM)
def a_edge(rng): return single_function(rng, EDGE)
def a_format(rng): return single_function(rng, FORMATTING)
def a_boolean(rng): return single_function(rng, BOOLEAN)


# ---------------------------------------------------------------- A3 broken import after a module rename (L2)
def a_import(rng):
    old, new = pick(rng, MODS, 2)
    fn = pick(rng, ["subtotal", "tax_for", "fee_for", "price_of", "shipping_for"])
    rate = rng.choice([5, 8, 10, 12, 15])
    items = [rng.randint(1, 50) for _ in range(rng.randint(3, 6))]
    helper = dedent(f"""
        RATE = {rate}


        def {fn}(amount):
            return amount * RATE // 100
    """)
    main = dedent(f"""
        from {old} import {fn}

        ITEMS = {items}


        def main():
            total = sum(ITEMS) + sum({fn}(x * 100) for x in ITEMS) // 100
            print("total:", total)


        if __name__ == "__main__":
            main()
    """)
    expected = sum(items) + sum(x * 100 * rate // 100 for x in items) // 100
    verify = (f"rc, out, err = run(['python3', 'main.py'])\ncheck(rc == 0, 'main.py fails: ' + err[-200:])\n"
              f"check(out.strip() == 'total: {expected}', 'wrong output: ' + out[-100:])\n"
              f"check(os.path.isfile('{new}.py'), '{new}.py must stay')\n"
              f"got = pyjson('import json, {new}; print(json.dumps([{new}.{fn}(x) for x in (100, 250, 999)]))')\n"
              f"check(got == {[x * rate // 100 for x in (100, 250, 999)]}, '{new}.{fn} changed')\n")
    return dict(objective=f"`python3 main.py` crashes after the module `{old}.py` was renamed to `{new}.py`. Make "
                          f"main.py run again and print the correct total. Keep `{new}.py` as the module name.",
                files={f"{new}.py": helper, "main.py": main},
                observe="ls\n" + show("main.py", f"{new}.py") + "\n" + runshow("python3 main.py"),
                verify=verify, reference=f"sed -i 's/^from {old} import/from {new} import/' main.py\n")


# ---------------------------------------------------------------- A5 signature regression across callers (L3)
def a_signature(rng):
    lib, fn = pick(rng, ["accounts", "users", "people", "members"]), pick(rng, ["make_user", "new_member", "build_profile"])
    names = pick(rng, ["ada", "bob", "cleo", "dan", "eve", "finn", "gus", "hana"], 3)
    ages = [rng.randint(18, 70) for _ in names]
    libsrc = dedent(f"""
        def {fn}(email, name, age):
            \"\"\"Signature changed in v2: email now comes first.\"\"\"
            return {{"name": name, "age": age, "email": email}}


        def describe(user):
            return "%s (%d) <%s>" % (user["name"], user["age"], user["email"])
    """)
    rows = ", ".join(f'("{n}", {a}, "{n}@example.com")' for n, a in zip(names, ages))
    app = dedent(f"""
        from {lib} import {fn}, describe

        PEOPLE = [{rows}]

        for name, age, email in PEOPLE:
            print(describe({fn}(name, age, email)))
    """)
    report = dedent(f"""
        from {lib} import {fn}

        users = [{fn}(n, a, e) for n, a, e in [{rows}]]
        print("oldest:", max(users, key=lambda u: u["age"])["name"])
    """)
    exp_app = "\n".join("%s (%d) <%s>" % (n, a, n + "@example.com") for n, a in zip(names, ages))
    oldest = names[ages.index(max(ages))]
    verify = (f"rc, out, err = run(['python3', 'app.py'])\ncheck(rc == 0 and out.strip() == {exp_app!r}, 'app.py output wrong: ' + (out + err)[-200:])\n"
              f"rc, out, err = run(['python3', 'report.py'])\ncheck(rc == 0 and out.strip() == 'oldest: {oldest}', 'report.py output wrong: ' + (out + err)[-200:])\n"
              f"got = pyjson('import json, inspect, {lib}; print(json.dumps(list(inspect.signature({lib}.{fn}).parameters)))')\n"
              f"check(got == ['email', 'name', 'age'], 'signature of {fn} must stay (email, name, age)')\n")
    ref = (f"sed -i 's/{fn}(name, age, email)/{fn}(email, name, age)/' app.py\n"
           f"sed -i 's/{fn}(n, a, e)/{fn}(e, n, a)/' report.py\n")
    return dict(objective=f"`{lib}.{fn}` changed its signature to ({fn}(email, name, age)). `python3 app.py` and "
                          f"`python3 report.py` now produce wrong output or crash. Fix the callers; do not change "
                          f"the signature of `{fn}`.",
                files={f"{lib}.py": libsrc, "app.py": app, "report.py": report},
                observe="ls\n" + show(f"{lib}.py", "app.py", "report.py") + "\n" + runshow("python3 app.py") + "\n" + runshow("python3 report.py"),
                verify=verify, reference=ref)


# ---------------------------------------------------------------- A8 shared mutable state (L3)
def a_shared_state(rng):
    cls = pick(rng, ["Cart", "Basket", "Playlist", "Inbox"])
    item = {"Cart": "item", "Basket": "fruit", "Playlist": "song", "Inbox": "message"}[cls]
    mod = cls.lower()
    src = dedent(f"""
        class {cls}:
            {item}s = []

            def __init__(self, owner):
                self.owner = owner

            def add(self, {item}):
                self.{item}s.append({item})
                return len(self.{item}s)

            def count(self):
                return len(self.{item}s)
    """)
    good = src.replace(f"    {item}s = []\n\n", "").replace("        self.owner = owner\n",
                                                                   f"        self.owner = owner\n        self.{item}s = []\n")
    a, b = pick(rng, ["ada", "bob", "cleo", "dan", "eve"], 2)
    k = rng.randint(2, 4)
    demo = dedent(f"""
        from {mod} import {cls}

        x = {cls}("{a}")
        y = {cls}("{b}")
        for i in range({k}):
            x.add("{item}%d" % i)
        y.add("other")
        print(x.owner, x.count())
        print(y.owner, y.count())
    """)
    code = (f"import json, {mod}\np = {mod}.{cls}('p'); q = {mod}.{cls}('q')\nr = [p.add('a'), p.add('b'), q.add('c')]\n"
            f"print(json.dumps([r, p.count(), q.count(), {mod}.{cls}('z').count()]))")
    verify = (f"check(pyjson({code!r}) == [[1, 2, 1], 2, 1, 0], 'instances still share state')\n"
              f"rc, out, err = run(['python3', 'demo.py'])\ncheck(rc == 0 and out.split() == ['{a}', '{k}', '{b}', '1'], 'demo output wrong: ' + out[-100:])\n")
    return dict(objective=f"Every `{cls}` instance in `{mod}.py` should keep its own list of {item}s, but adding to one "
                          f"{cls.lower()} changes the others (see `python3 demo.py`: {a} should have {k}, {b} 1). Fix `{mod}.py`.",
                files={f"{mod}.py": src, "demo.py": demo},
                observe=show(f"{mod}.py", "demo.py") + "\n" + runshow("python3 demo.py"),
                verify=verify, reference=heredoc(f"{mod}.py", good))


# ---------------------------------------------------------------- A10 API contract regression (L3)
def a_api_contract(rng):
    ids = rng.sample(range(1, 60), 4)
    names = pick(rng, ["ada", "bob", "cleo", "dan", "eve", "finn", "gus", "hana", "ivan", "jade"], 4)
    data = {i: n for i, n in zip(ids, names)}
    store = dedent(f"""
        _ROWS = {data!r}


        def get_users():
            \"\"\"Return users. (Refactored: now keyed by id for faster lookup.)\"\"\"
            return {{uid: {{"id": uid, "name": name}} for uid, name in _ROWS.items()}}
    """)
    doc = dedent("""
        # API

        `store.get_users()` returns a **list** of user dicts `{"id": int, "name": str}` sorted by ascending id.
    """)
    cli = dedent("""
        from store import get_users

        for u in get_users():
            print("%3d  %s" % (u["id"], u["name"]))
    """)
    exp = [{"id": i, "name": data[i]} for i in sorted(ids)]
    exp_cli = "\n".join("%3d  %s" % (u["id"], u["name"]) for u in exp)
    verify = (f"got = pyjson('import json, store; print(json.dumps(store.get_users()))')\n"
              f"check(got == {exp!r}, 'get_users() does not follow API.md')\n"
              f"rc, out, err = run(['python3', 'cli.py'])\ncheck(rc == 0 and out.rstrip() == {exp_cli!r}, 'cli.py output wrong')\n")
    good = store.replace("    return {uid: {\"id\": uid, \"name\": name} for uid, name in _ROWS.items()}",
                         "    return [{\"id\": uid, \"name\": _ROWS[uid]} for uid in sorted(_ROWS)]")
    return dict(objective="`python3 cli.py` prints garbage or crashes since `store.py` was refactored. Make "
                          "`store.get_users()` follow the contract in API.md again so cli.py prints the users table.",
                files={"store.py": store, "API.md": doc, "cli.py": cli},
                observe=show("API.md", "store.py", "cli.py") + "\n" + runshow("python3 cli.py"),
                verify=verify, reference=heredoc("store.py", good))


# id, level, split, generator
TEMPLATES = [
    ("A1_offbyone", 1, "train", a_offbyone),
    ("A2_exceptions", 1, "train", a_exceptions),
    ("A3_import_rename", 2, "train", a_import),
    ("A4_transform", 2, "train", a_transform),
    ("A5_signature", 3, "train", a_signature),
    ("A6_edge_cases", 2, "dev", a_edge),
    ("A7_formatting", 1, "diag", a_format),
    ("A8_shared_state", 3, "diag", a_shared_state),
    ("A9_boolean", 1, "blind", a_boolean),
    ("A10_api_contract", 3, "blind", a_api_contract),
]
