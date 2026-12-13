"""Category C: SQL / SQLite engineering templates (verified on the resulting database file)."""
from __future__ import annotations

import sqlite3

from tasks_common import PEOPLE, WORDS, Reject, heredoc, pick

DUMP = r'''python3 - <<'PYEOF'
import sqlite3
c = sqlite3.connect("app.db")
for name, sql in c.execute("select name, sql from sqlite_master where sql is not null order by type desc, name"):
    print(sql + ";")
for (t,) in c.execute("select name from sqlite_master where type='table' order by name"):
    cols = [r[1] for r in c.execute("pragma table_info(%s)" % t)]
    rows = c.execute("select * from %s" % t).fetchall()
    print("\n-- %s (%d rows): %s" % (t, len(rows), ", ".join(cols)))
    for r in rows[:25]:
        print("   ", r)
PYEOF'''


def obs(extra=""):
    return "echo '$ ls'; ls; echo; echo '# schema and rows of app.db'; " + DUMP + ("\n" + extra if extra else "")


def mkdb(sql: str) -> str:
    return "python3 - <<'PYEOF'\nimport sqlite3\nc = sqlite3.connect('app.db')\nc.executescript(" + repr(sql) + ")\nc.commit()\nPYEOF\n"


def py_sql(sql: str) -> str:
    """Reference solution: apply SQL with python3's sqlite3 (there is no sqlite3 CLI in the sandbox)."""
    return "python3 - <<'PYEOF'\nimport sqlite3\nc = sqlite3.connect('app.db')\nc.executescript(" + repr(sql) + ")\nc.commit()\nPYEOF\n"


def host(setup: str, ref: str, query: str):
    c = sqlite3.connect(":memory:")
    c.executescript(setup)
    c.executescript(ref)
    out = [list(r) for r in c.execute(query).fetchall()]
    c.close()
    return out


def rows_check(query, expected, what):
    return f"check([list(r) for r in q('app.db', {query!r})] == {expected!r}, {what!r})\n"


def ins(table, cols, rows):
    return "".join(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(repr(v) for v in r)});\n" for r in rows)


def write_test_copy():
    """Verifier snippet: copy app.db to /tmp so write-probes never touch the graded file."""
    return "import shutil; shutil.copy('app.db', '/tmp/probe.db'); P = sqlite3.connect('/tmp/probe.db')\n"


# ---------------------------------------------------------------- C1 fix a report query (L1)
def c_fix_query(rng):
    variant = rng.randrange(4)
    custs = pick(rng, PEOPLE, 6)
    if variant == 0:
        thr = rng.choice([50, 100, 150])
        setup = "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount INTEGER);\n" + ins(
            "orders", ["customer", "amount"], [(rng.choice(custs), rng.choice([20, 30, 50, 70, 100])) for _ in range(14)])
        good = f"SELECT customer, SUM(amount) AS total FROM orders GROUP BY customer HAVING SUM(amount) >= {thr} ORDER BY customer;"
        bad = f"SELECT customer, SUM(amount) AS total FROM orders WHERE amount >= {thr} GROUP BY customer ORDER BY customer;"
        spec = f"one row per customer whose TOTAL order amount is at least {thr}: (customer, total), ordered by customer"
        hidden = "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount INTEGER);\n" + ins(
            "orders", ["customer", "amount"], [("zed", thr - 1), ("amy", thr), ("amy", 1), ("kim", thr // 2), ("kim", thr // 2), ("lou", thr + 5)])
    elif variant == 1:
        setup = "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, stock INTEGER, min_stock INTEGER);\n" + ins(
            "products", ["name", "stock", "min_stock"], [(w, rng.randint(0, 20), rng.randint(3, 10)) for w in pick(rng, WORDS, 8)])
        good = "SELECT name, stock FROM products WHERE stock < min_stock ORDER BY stock, name;"
        bad = "SELECT name, stock FROM products WHERE stock <= min_stock ORDER BY name;"
        spec = "the products whose stock is strictly below min_stock: (name, stock), ordered by stock then name"
        hidden = "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, stock INTEGER, min_stock INTEGER);\n" + ins(
            "products", ["name", "stock", "min_stock"], [("a", 5, 5), ("b", 4, 5), ("c", 0, 1), ("d", 9, 2), ("e", 1, 9)])
    elif variant == 2:
        depts = pick(rng, ["sales", "ops", "eng", "hr", "legal"], 3)
        setup = "CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER);\n" + ins(
            "staff", ["name", "dept", "salary"], [(p, rng.choice(depts), rng.randrange(30, 90) * 1000) for p in custs])
        good = "SELECT dept, COUNT(*) AS n, MAX(salary) AS top FROM staff GROUP BY dept ORDER BY dept;"
        bad = "SELECT dept, COUNT(*) AS n, MAX(salary) AS top FROM staff ORDER BY dept;"
        spec = "one row per department: (dept, number of staff, highest salary), ordered by dept"
        hidden = "CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER);\n" + ins(
            "staff", ["name", "dept", "salary"], [("x", "b", 5), ("y", "a", 7), ("z", "b", 9), ("w", "c", 1)])
    else:
        setup = ("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);\nCREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER);\n"
                 + ins("customers", ["id", "name"], [(i + 1, n) for i, n in enumerate(custs)])
                 + ins("orders", ["customer_id", "amount"], [(rng.randint(1, 4), rng.randint(5, 60)) for _ in range(8)]))
        good = "SELECT c.name, COUNT(o.id) AS orders FROM customers c LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY c.name;"
        bad = "SELECT c.name, COUNT(o.id) AS orders FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY c.name;"
        spec = "every customer with their number of orders (0 for customers without orders): (name, orders), ordered by name"
        hidden = ("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);\nCREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER);\n"
                  + ins("customers", ["id", "name"], [(1, "q"), (2, "p"), (3, "r")]) + ins("orders", ["customer_id", "amount"], [(2, 1), (2, 2)]))
    exp_main = host(setup, "", good)
    exp_hidden = host(hidden, "", good)
    v = ("sql = read('report.sql')\n"
         "check(sql.strip(), 'report.sql is empty')\n"
         f"check([list(r) for r in q('app.db', sql)] == {exp_main!r}, 'report.sql returns wrong rows on app.db')\n"
         f"H = sqlite3.connect(':memory:'); H.executescript({hidden!r})\n"
         "try: got = [list(r) for r in H.execute(sql).fetchall()]\nexcept sqlite3.Error as e: fail('report.sql fails on other data: %s' % e)\n"
         f"check(got == {exp_hidden!r}, 'report.sql is not correct in general (wrong on other data)')\n"
         f"check(q('app.db', 'select count(*) from sqlite_master')[0][0] == {len(setup.split('CREATE')) - 1}, 'schema changed')\n")
    return dict(objective=f"The query in report.sql should return {spec}, but it returns wrong results. Fix report.sql "
                          f"(do not modify the database).",
                files={"report.sql": bad + "\n"}, setup=mkdb(setup),
                observe=obs("echo '$ cat report.sql'; cat report.sql"), verify=v, reference=heredoc("report.sql", good))


# ---------------------------------------------------------------- C2 targeted record update (L1)
def c_update(rng):
    variant = rng.randrange(3)
    if variant == 0:
        cut = f"2024-0{rng.randint(3, 8)}-15"
        rows = [(i + 1, f"2024-0{rng.randint(1, 9)}-{rng.randint(10, 28)}", rng.choice(["pending", "shipped", "pending", "cancelled"])) for i in range(12)]
        setup = "CREATE TABLE orders (id INTEGER PRIMARY KEY, placed TEXT, status TEXT);\n" + ins("orders", ["id", "placed", "status"], rows)
        ref = f"UPDATE orders SET status = 'cancelled' WHERE status = 'pending' AND placed < '{cut}';"
        obj = f"Cancel stale orders: every order that is still 'pending' and was placed before {cut} must get status 'cancelled'. Do not change any other row."
        query = "select id, placed, status from orders order by id"
    elif variant == 1:
        cat = pick(rng, ["books", "toys", "tools"])
        rows = [(i + 1, f"{w}", rng.choice(["books", "toys", "tools"]), rng.randrange(100, 900, 10)) for i, w in enumerate(pick(rng, WORDS, 10))]
        setup = "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price_cents INTEGER);\n" + ins("items", ["id", "name", "category", "price_cents"], rows)
        ref = f"UPDATE items SET price_cents = price_cents + price_cents / 10 WHERE category = '{cat}';"
        obj = f"Raise the price of every item in category '{cat}' by 10% (price_cents + price_cents / 10, integer division). Other items must not change."
        query = "select * from items order by id"
    else:
        cut = f"2024-{rng.randint(2, 11):02d}-01"
        rows = [(i + 1, p, f"2024-{rng.randint(1, 12):02d}-{rng.randint(10, 28)}", 1) for i, p in enumerate(pick(rng, PEOPLE, 10))]
        setup = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, last_login TEXT, active INTEGER);\n" + ins("users", ["id", "name", "last_login", "active"], rows)
        ref = f"UPDATE users SET active = 0 WHERE last_login < '{cut}';"
        obj = f"Deactivate (active = 0) every user whose last_login is before {cut}. Keep all rows; change nothing else."
        query = "select * from users order by id"
    exp = host(setup, ref, query)
    if exp == host(setup, "", query):
        raise Reject("update would change nothing")
    v = rows_check(query, exp, "table contents wrong after the update")
    return dict(objective=obj, files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C3 enforce uniqueness with existing duplicates (L2)
def c_unique(rng):
    ppl = pick(rng, PEOPLE, 7)
    rows, emails = [], []
    for i, p in enumerate(ppl):
        e = f"{p}@example.com"
        rows.append((i + 1, p, e))
        emails.append(e)
    for j in range(rng.randint(2, 3)):
        e = rng.choice(emails)
        rows.append((len(rows) + 1, e.split("@")[0] + str(j), e))
    setup = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT);\n" + ins("users", ["id", "name", "email"], rows)
    ref = "DELETE FROM users WHERE id NOT IN (SELECT MIN(id) FROM users GROUP BY email);\nCREATE UNIQUE INDEX users_email_unique ON users(email);"
    exp = host(setup, ref, "select * from users order by id")
    v = (rows_check("select * from users order by id", exp, "wrong rows kept (keep the lowest id per email)")
         + write_test_copy()
         + "dup = P.execute('select email from users limit 1').fetchone()[0]\n"
           "try:\n    P.execute('insert into users (name, email) values (?, ?)', ('x', dup)); P.commit(); fail('duplicate email still accepted')\n"
           "except sqlite3.IntegrityError:\n    pass\n"
           "try:\n    P.execute('insert into users (name, email) values (?, ?)', ('y', 'new@example.com')); P.commit()\n"
           "except sqlite3.Error as e:\n    fail('valid insert rejected: %s' % e)\n")
    return dict(objective="Emails in the users table must be unique. Remove duplicate users, keeping for each email the "
                          "row with the lowest id, and make the database reject duplicate emails from now on.",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C4 data migration: split a column (L2)
def c_split_name(rng):
    ppl = pick(rng, PEOPLE, 6)
    last = pick(rng, ["Smith", "Lee", "Khan", "Garcia", "Novak", "Okafor", "Ito", "Silva"], 6)
    rows = [(i + 1, f"{p.title()} {l}", f"{p}@example.com") for i, (p, l) in enumerate(zip(ppl, last))]
    setup = "CREATE TABLE people (id INTEGER PRIMARY KEY, full_name TEXT, email TEXT);\n" + ins("people", ["id", "full_name", "email"], rows)
    ref = ("ALTER TABLE people ADD COLUMN first_name TEXT;\nALTER TABLE people ADD COLUMN last_name TEXT;\n"
           "UPDATE people SET first_name = substr(full_name, 1, instr(full_name, ' ') - 1), last_name = substr(full_name, instr(full_name, ' ') + 1);")
    exp = host(setup, ref, "select id, full_name, email, first_name, last_name from people order by id")
    v = rows_check("select id, full_name, email, first_name, last_name from people order by id", exp,
                   "people rows wrong after migration (need first_name and last_name, keep other columns)")
    return dict(objective="Add the columns first_name and last_name to the people table and fill them by splitting "
                          "full_name at the first space. Keep every existing column and row unchanged.",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C5 orphan rows + foreign key (L3)
def c_foreign_key(rng):
    ppl = pick(rng, PEOPLE, 5)
    custs = [(i + 1, p) for i, p in enumerate(ppl)]
    orders = [(i + 1, rng.randint(1, 7), rng.randint(5, 90)) for i in range(10)]
    setup = ("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);\n"
             "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER);\n"
             + ins("customers", ["id", "name"], custs) + ins("orders", ["id", "customer_id", "amount"], orders))
    ref = ("DELETE FROM orders WHERE customer_id NOT IN (SELECT id FROM customers);\n"
           "CREATE TABLE orders_new (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), amount INTEGER);\n"
           "INSERT INTO orders_new SELECT id, customer_id, amount FROM orders;\nDROP TABLE orders;\nALTER TABLE orders_new RENAME TO orders;")
    exp = host(setup, ref, "select id, customer_id, amount from orders order by id")
    v = (rows_check("select id, customer_id, amount from orders order by id", exp, "orders rows wrong (delete only orphans)")
         + rows_check("select * from customers order by id", [list(c) for c in custs], "customers must not change")
         + "fks = q('app.db', 'pragma foreign_key_list(orders)')\n"
           "check(any(r[2] == 'customers' and r[3] == 'customer_id' for r in fks), 'orders.customer_id has no foreign key to customers')\n"
         + write_test_copy()
         + "P.execute('pragma foreign_keys = on')\n"
           "try:\n    P.execute('insert into orders (customer_id, amount) values (999, 1)'); P.commit(); fail('orphan insert still accepted')\n"
           "except sqlite3.IntegrityError:\n    pass\n")
    return dict(objective="Some orders reference customers that no longer exist. Delete those orphan orders, then make "
                          "orders.customer_id a real foreign key to customers(id) (SQLite needs the table rebuilt), "
                          "keeping the ids and data of all valid orders.",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C6 fix a view (L2)
def c_view(rng):
    depts = pick(rng, ["sales", "ops", "eng", "hr", "legal"], 3)
    rows = [(i + 1, p, rng.choice(depts), rng.randrange(30, 90) * 1000) for i, p in enumerate(pick(rng, PEOPLE, 8))]
    base = "CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER);\n" + ins("staff", ["id", "name", "dept", "salary"], rows)
    setup = base + "CREATE VIEW dept_summary AS SELECT dept, COUNT(*) AS headcount, SUM(salary) AS avg_salary FROM staff;\n"
    good = "SELECT dept, COUNT(*) AS headcount, ROUND(AVG(salary), 2) AS avg_salary FROM staff GROUP BY dept"
    ref = "DROP VIEW dept_summary;\nCREATE VIEW dept_summary AS " + good + ";"
    exp = host(setup, ref, "select * from dept_summary order by dept")
    extra = ins("staff", ["name", "dept", "salary"], [("new1", "zzz", 1000), ("new2", "zzz", 2000), ("new3", depts[0], 5)])
    exp2 = host(setup + extra, ref, "select * from dept_summary order by dept")
    v = (rows_check("select * from dept_summary order by dept", exp, "dept_summary returns wrong rows")
         + write_test_copy() + f"P.executescript({extra!r})\n"
         + f"check([list(r) for r in P.execute('select * from dept_summary order by dept')] == {exp2!r}, 'view is wrong for new data')\n"
         + rows_check("select * from staff order by id", [list(r) for r in rows], "staff must not change"))
    return dict(objective="The view dept_summary should return one row per department with (dept, headcount, "
                          "avg_salary) where avg_salary is the average salary rounded to 2 decimals. Fix the view.",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C7 import CSV rows, skipping existing (L1)
def c_import_csv(rng):
    words = pick(rng, WORDS, 9)
    existing = [(f"SKU{100 + i}", w, rng.randint(1, 50)) for i, w in enumerate(words[:5])]
    new = [(f"SKU{100 + i}", w, rng.randint(1, 50)) for i, w in enumerate(words[3:], start=3)]
    setup = "CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, qty INTEGER);\n" + ins("products", ["sku", "name", "qty"], existing)
    csv = "sku,name,qty\n" + "".join(f"{s},{n},{q}\n" for s, n, q in new)
    ref = "".join(f"INSERT OR IGNORE INTO products VALUES ('{s}', '{n}', {q});\n" for s, n, q in new)
    exp = host(setup, ref, "select * from products order by sku")
    v = rows_check("select * from products order by sku", exp, "products wrong: add only rows whose sku is new; keep existing rows unchanged")
    return dict(objective="Import new_products.csv into the products table. Rows whose sku already exists must be "
                          "skipped (keep the existing row as it is).",
                files={"new_products.csv": csv}, setup=mkdb(setup),
                observe=obs("echo '$ cat new_products.csv'; cat new_products.csv"), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C8 column type repair with a dependent view (L3)
def c_retype(rng):
    vals = [rng.randint(50, 5000) for _ in range(8)]
    rows = [(i + 1, pick(rng, PEOPLE), f"{v:,}") for i, v in enumerate(vals)]
    thr = 1000
    setup = ("CREATE TABLE payments (id INTEGER PRIMARY KEY, payer TEXT, amount TEXT);\n" + ins("payments", ["id", "payer", "amount"], rows)
             + f"CREATE VIEW big_payments AS SELECT id, payer, amount FROM payments WHERE amount > {thr};\n")
    ref = ("DROP VIEW big_payments;\nCREATE TABLE p2 (id INTEGER PRIMARY KEY, payer TEXT, amount INTEGER);\n"
           "INSERT INTO p2 SELECT id, payer, CAST(REPLACE(amount, ',', '') AS INTEGER) FROM payments;\nDROP TABLE payments;\n"
           f"ALTER TABLE p2 RENAME TO payments;\nCREATE VIEW big_payments AS SELECT id, payer, amount FROM payments WHERE amount > {thr};")
    exp = host(setup, ref, "select id, payer, amount, typeof(amount) from payments order by id")
    expv = host(setup, ref, "select * from big_payments order by id")
    v = (rows_check("select id, payer, amount, typeof(amount) from payments order by id", exp, "payments.amount must hold integers with the same values")
         + "decl = [r[2].upper() for r in q('app.db', 'pragma table_info(payments)') if r[1] == 'amount']\n"
           "check(decl and 'INT' in decl[0], 'amount column must be declared INTEGER')\n"
         + rows_check("select * from big_payments order by id", expv, f"big_payments must list payments above {thr}"))
    return dict(objective=f"payments.amount is stored as TEXT with thousands separators (e.g. '1,234'), so the view "
                          f"big_payments (amount > {thr}) gives wrong results. Change amount to an INTEGER column holding "
                          f"the same values (keep ids and payers) and make big_payments work correctly.",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C9 delete duplicate rows (L1)
def c_dedupe(rng):
    skus = [f"S{rng.randint(10, 99)}" for _ in range(4)]
    whs = ["north", "south"]
    rows = []
    for i in range(11):
        rows.append((i + 1, rng.choice(skus), rng.choice(whs), rng.randint(1, 30)))
    setup = "CREATE TABLE stock (id INTEGER PRIMARY KEY, sku TEXT, warehouse TEXT, qty INTEGER);\n" + ins("stock", ["id", "sku", "warehouse", "qty"], rows)
    ref = "DELETE FROM stock WHERE id NOT IN (SELECT MIN(id) FROM stock GROUP BY sku, warehouse);"
    exp = host(setup, ref, "select * from stock order by id")
    v = rows_check("select * from stock order by id", exp, "stock rows wrong (keep the lowest id per sku and warehouse)")
    return dict(objective="The stock table has duplicate rows for the same (sku, warehouse). Delete the duplicates, "
                          "keeping only the row with the lowest id for each (sku, warehouse).",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


# ---------------------------------------------------------------- C10 rename a column used by a view and an index (L3)
def c_rename_column(rng):
    rows = [(i + 1, w, rng.randint(0, 25)) for i, w in enumerate(pick(rng, WORDS, 8))]
    lim = rng.choice([5, 8, 10])
    setup = ("CREATE TABLE inventory (id INTEGER PRIMARY KEY, item TEXT, qty INTEGER);\n" + ins("inventory", ["id", "item", "qty"], rows)
             + "CREATE INDEX inventory_qty ON inventory(qty);\n"
             + f"CREATE VIEW low_stock AS SELECT item, qty FROM inventory WHERE qty < {lim};\n")
    ref = ("DROP VIEW low_stock;\nDROP INDEX inventory_qty;\nALTER TABLE inventory RENAME COLUMN qty TO quantity;\n"
           "CREATE INDEX inventory_quantity ON inventory(quantity);\n"
           f"CREATE VIEW low_stock AS SELECT item, quantity FROM inventory WHERE quantity < {lim};")
    exp = host(setup, ref, "select id, item, quantity from inventory order by id")
    expv = host(setup, ref, "select * from low_stock order by item")
    v = (rows_check("select id, item, quantity from inventory order by id", exp, "inventory must have column quantity with the same data")
         + "cols = [r[1] for r in q('app.db', 'pragma table_info(inventory)')]\ncheck('qty' not in cols, 'old column qty still exists')\n"
         + rows_check("select * from low_stock order by item", expv, "low_stock view wrong")
         + "vcols = [r[1] for r in q('app.db', 'pragma table_info(low_stock)')]\ncheck(vcols == ['item', 'quantity'], 'low_stock must expose (item, quantity)')\n"
         + "idx = [r for r in q('app.db', \"select name from sqlite_master where type='index' and tbl_name='inventory'\")]\n"
           "cov = [q('app.db', \"pragma index_info('%s')\" % n[0]) for n in idx]\n"
           "check(any(c and c[0][2] == 'quantity' for c in cov), 'no index on quantity')\n")
    return dict(objective=f"Rename the column inventory.qty to quantity. The view low_stock (items with fewer than "
                          f"{lim} in stock) must keep working and expose (item, quantity), and the index on the "
                          f"column must be kept (on quantity). Keep all data.",
                files={}, setup=mkdb(setup), observe=obs(), verify=v, reference=py_sql(ref))


TEMPLATES = [
    ("C1_fix_query", 1, "train", c_fix_query),
    ("C2_update", 1, "train", c_update),
    ("C3_unique", 2, "train", c_unique),
    ("C4_split_column", 2, "train", c_split_name),
    ("C5_foreign_key", 3, "train", c_foreign_key),
    ("C6_fix_view", 2, "dev", c_view),
    ("C7_import_csv", 1, "diag", c_import_csv),
    ("C8_retype", 3, "diag", c_retype),
    ("C9_dedupe", 1, "blind", c_dedupe),
    ("C10_rename_column", 3, "blind", c_rename_column),
]
