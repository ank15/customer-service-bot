"""SQLite storage: schema, seed loader, and read queries.

Money is stored as integer cents (never floats) and dates as ISO strings.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from app import config

SCHEMA = """
DROP TABLE IF EXISTS traces;
DROP TABLE IF EXISTS escalations;
DROP TABLE IF EXISTS exchanges;
DROP TABLE IF EXISTS pending_actions;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS variants;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE
);
CREATE TABLE products (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL
);
CREATE TABLE variants (
    id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL REFERENCES products(id),
    size TEXT NOT NULL, color TEXT NOT NULL,
    price_cents INTEGER NOT NULL, stock INTEGER NOT NULL CHECK (stock >= 0)
);
CREATE TABLE orders (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL,              -- placed | shipped | delivered
    ordered_on TEXT NOT NULL, delivered_on TEXT,
    total_cents INTEGER NOT NULL
);
CREATE TABLE order_items (
    id TEXT PRIMARY KEY,               -- e.g. O1001-1
    order_id TEXT NOT NULL REFERENCES orders(id),
    variant_id TEXT NOT NULL REFERENCES variants(id),
    quantity INTEGER NOT NULL,
    unit_price_cents INTEGER NOT NULL,
    final_sale INTEGER NOT NULL DEFAULT 0
);
-- Actions the agent has PROPOSED. Only the approval endpoint (driven by a
-- human clicking a button) may move status to 'approved'.
CREATE TABLE pending_actions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    action_type TEXT NOT NULL,         -- exchange
    payload TEXT NOT NULL,             -- JSON
    status TEXT NOT NULL,              -- awaiting_customer | approved | declined | executed | superseded
    created_at TEXT NOT NULL, decided_at TEXT
);
CREATE TABLE exchanges (
    id TEXT PRIMARY KEY,
    order_item_id TEXT NOT NULL REFERENCES order_items(id),
    customer_id TEXT NOT NULL REFERENCES customers(id),
    new_variant_id TEXT NOT NULL REFERENCES variants(id),
    price_difference_cents INTEGER NOT NULL,
    pending_action_id TEXT,
    created_on TEXT NOT NULL
);
CREATE TABLE escalations (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL, customer_id TEXT NOT NULL,
    reason TEXT NOT NULL, summary TEXT NOT NULL, created_at TEXT NOT NULL
);
-- One row per event in a conversation (classification, tool call, reply...).
CREATE TABLE traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL, turn INTEGER NOT NULL,
    kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def connect(path: Path | str = config.DB_PATH) -> sqlite3.Connection:
    # check_same_thread=False lets FastAPI's worker threads share the connection.
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection, seed_path: Path = config.SEED_PATH,
            today: date | None = None) -> None:
    """(Re)create all tables and load the seed, resolving relative dates against `today`."""
    today = today or config.today()
    seed = json.loads(Path(seed_path).read_text())

    def days_ago(n: int | None) -> str | None:
        return None if n is None else (today - timedelta(days=n)).isoformat()

    with conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (:id, :name, :email)", seed["customers"])
        conn.executemany("INSERT INTO products VALUES (:id, :name, :category)", seed["products"])
        conn.executemany(
            "INSERT INTO variants VALUES (:id, :product_id, :size, :color, :price_cents, :stock)",
            seed["variants"],
        )
        prices = {v["id"]: v["price_cents"] for v in seed["variants"]}
        for o in seed["orders"]:
            total = sum(prices[i["variant_id"]] * i["quantity"] for i in o["items"])
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                (o["id"], o["customer_id"], o["status"], days_ago(o["ordered_days_ago"]),
                 days_ago(o["delivered_days_ago"]), total),
            )
            for n, item in enumerate(o["items"], start=1):
                conn.execute(
                    "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)",
                    (f"{o['id']}-{n}", o["id"], item["variant_id"], item["quantity"],
                     prices[item["variant_id"]], int(item.get("final_sale", False))),
                )
        for n, ex in enumerate(seed["exchanges"], start=1):
            customer_id = conn.execute(
                "SELECT o.customer_id FROM order_items i JOIN orders o ON o.id = i.order_id "
                "WHERE i.id = ?", (ex["order_item_id"],),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO exchanges VALUES (?, ?, ?, ?, 0, NULL, ?)",
                (f"EX-SEED-{n}", ex["order_item_id"], customer_id, ex["new_variant_id"],
                 days_ago(ex["days_ago"])),
            )


# ---------------------------------------------------------------- read queries

def list_orders(conn: sqlite3.Connection, customer_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM orders WHERE customer_id = ? ORDER BY ordered_on DESC", (customer_id,)
    ).fetchall()


def get_order(conn: sqlite3.Connection, order_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()


def get_order_items(conn: sqlite3.Connection, order_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT i.*, v.size, v.color, p.id AS product_id, p.name AS product_name, p.category,
                  (SELECT new_variant_id FROM exchanges e WHERE e.order_item_id = i.id
                   ORDER BY created_on DESC LIMIT 1) AS exchanged_to
           FROM order_items i
           JOIN variants v ON v.id = i.variant_id
           JOIN products p ON p.id = v.product_id
           WHERE i.order_id = ? ORDER BY i.id""",
        (order_id,),
    ).fetchall()


def get_order_item(conn: sqlite3.Connection, item_id: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT i.*, o.customer_id, o.status AS order_status, o.delivered_on, o.total_cents,
                  p.category
           FROM order_items i
           JOIN orders o ON o.id = i.order_id
           JOIN variants v ON v.id = i.variant_id
           JOIN products p ON p.id = v.product_id
           WHERE i.id = ?""",
        (item_id,),
    ).fetchone()


def get_variant(conn: sqlite3.Connection, variant_id: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT v.*, p.name AS product_name, p.category
           FROM variants v JOIN products p ON p.id = v.product_id WHERE v.id = ?""",
        (variant_id,),
    ).fetchone()


_SIZE_WORDS = {"small": "s", "medium": "m", "large": "l", "xlarge": "xl"}
_STOPWORDS = {"size", "in", "the", "a", "an", "for", "of", "color", "colour", "pair", "and"}


def search_variants(conn: sqlite3.Connection, query: str) -> list[sqlite3.Row]:
    """Forgiving keyword search: every word must match the product name, category,
    ids, color, or size ("large" == "L"). Models phrase queries naturally
    ("Classic Cotton Tee Large Black"), so the tool adapts to them, not the reverse."""
    q = query.lower().replace("extra large", "xlarge").replace("-", " ")
    words = [_SIZE_WORDS.get(w, w) for w in q.split() if w not in _STOPWORDS]
    rows = conn.execute(
        """SELECT v.*, p.name AS product_name, p.category
           FROM variants v JOIN products p ON p.id = v.product_id ORDER BY p.id, v.id"""
    ).fetchall()

    def matches(r: sqlite3.Row, w: str) -> bool:
        if w.isdigit() or w in {"xs", "s", "m", "l", "xl", "xxl"}:   # a size: exact match only
            return w == r["size"].lower()
        text = f"{r['product_name']} {r['category']} {r['product_id']} {r['id']} {r['color']}"
        return w in text.lower()

    return [r for r in rows if all(matches(r, w) for w in words)]


def count_item_exchanges(conn: sqlite3.Connection, item_id: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM exchanges WHERE order_item_id = ?", (item_id,)
    ).fetchone()[0]


def count_recent_customer_exchanges(conn: sqlite3.Connection, customer_id: str,
                                    since: date) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM exchanges WHERE customer_id = ? AND created_on >= ?",
        (customer_id, since.isoformat()),
    ).fetchone()[0]


def get_pending_action(conn: sqlite3.Connection, action_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM pending_actions WHERE id = ?", (action_id,)).fetchone()


# ---------------------------------------------------------------- traces

def add_trace(conn: sqlite3.Connection, session_id: str, turn: int, kind: str,
              payload: dict) -> None:
    with conn:
        conn.execute(
            "INSERT INTO traces (session_id, turn, kind, payload, created_at) "
            "VALUES (?, ?, ?, ?, datetime('now'))",
            (session_id, turn, kind, json.dumps(payload, default=str)),
        )


def get_traces(conn: sqlite3.Connection, session_id: str) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM traces WHERE session_id = ? ORDER BY id",
                        (session_id,)).fetchall()


if __name__ == "__main__":
    c = connect()
    init_db(c)
    print(f"Seeded {config.DB_PATH}")
