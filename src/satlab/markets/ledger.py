"""Exact append-only accounting for a single-currency counterfactual account."""

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from satlab.core.store import canonical_json, key_string, timestamp
from satlab.markets.contracts import decimal_text, decimal_value

ZERO = Decimal(0)


def _positive(value, field, *, zero_allowed=False):
    value = decimal_value(value, field)
    if value < 0 or (not zero_allowed and value == 0):
        raise ValueError("Invalid " + field)
    return value


def _balance(entries):
    balances = defaultdict(Decimal)
    pending, positions = {}, {}
    for entry in entries:
        for bucket, value in entry["postings"].items():
            balances[bucket] += Decimal(value)
        if entry["kind"] == "reserve":
            pending[entry["order"]] = entry["detail"]
        elif entry["kind"] in ("fill", "release"):
            del pending[entry["order"]]
            if entry["kind"] == "fill":
                positions[entry["order"]] = entry["detail"] | {"settlement": None}
        elif entry["kind"] == "settle":
            positions[entry["order"]]["settlement"] = entry["detail"]
    if (
        sum(balances.values()) != ZERO
        or min(balances["cash"], balances["reserved"]) < ZERO
    ):
        raise ValueError("Unbalanced paper ledger")
    if balances["reserved"] != sum(Decimal(row["amount"]) for row in pending.values()):
        raise ValueError("Reservation projection differs from ledger")
    open_cost = sum(
        Decimal(row["cost"]) for row in positions.values() if row["settlement"] is None
    )
    realized = sum(
        (
            Decimal(row["settlement"]["payout"]) - Decimal(row["cost"])
            for row in positions.values()
            if row["settlement"] is not None
        ),
        ZERO,
    )
    if open_cost != balances["open_cost"] or realized != -balances["realized"]:
        raise ValueError("Position projection differs from ledger")
    return balances, pending, positions


class Ledger:
    def __init__(self, home, account):
        self.account = key_string(account, "account")
        self.path = Path(home) / "paper-ledger.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError("Invalid ledger path")
        with closing(self._connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS postings (
                       seq INTEGER PRIMARY KEY, account TEXT NOT NULL, op TEXT NOT NULL,
                       body TEXT NOT NULL, UNIQUE(account,op))""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS by_account ON postings(account, seq)"
            )
            db.commit()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=15)

    def _entries(self, db, through=None):
        rows = db.execute(
            "SELECT seq,body FROM postings WHERE account=? AND (? IS NULL OR seq<=?) ORDER BY seq",
            (self.account, through, through),
        )
        return [json.loads(body) | {"seq": seq} for seq, body in rows]

    def _post(self, op, kind, order, at, request, build):
        body = {
            "op": op,
            "kind": kind,
            "order": order,
            "at": timestamp(at, "ledger time"),
            "request": request,
        }
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            entries = self._entries(db)
            previous = next((entry for entry in entries if entry["op"] == op), None)
            if previous:
                fields = [key for key in body if key != "at" or kind != "settle"]
                if canonical_json(
                    {key: previous[key] for key in fields}
                ) != canonical_json({key: body[key] for key in fields}):
                    raise ValueError("Ledger operation ID conflict")
                return previous["seq"]
            if entries and body["at"] < timestamp(
                entries[-1]["at"], "last ledger time"
            ):
                raise ValueError("Ledger clock moved backward")
            postings, detail = build(entries, *_balance(entries))
            body.update(
                postings={key: decimal_text(value) for key, value in postings.items()},
                detail=detail,
            )
            _balance([*entries, body])
            return db.execute(
                "INSERT INTO postings(account,op,body) VALUES(?,?,?)",
                (self.account, op, canonical_json(body)),
            ).lastrowid

    def fund(self, cash, at):
        cash = _positive(cash, "initial cash")
        return self._post(
            "fund",
            "fund",
            None,
            at,
            decimal_text(cash),
            lambda entries, *_: ({"cash": cash, "capital": -cash}, {}),
        )

    def reserve(self, key, amount, terms, at):
        key_string(key, "reservation")
        amount = _positive(amount, "reservation")
        if (
            terms.get("currency") != "USD"
            or not terms.get("game_id")
            or not terms.get("authority")
        ):
            raise ValueError("Incomplete reservation terms")

        def build(entries, balances, pending, positions):
            if not entries or entries[0]["kind"] != "fund" or amount > balances["cash"]:
                raise ValueError("Insufficient unreserved cash")
            game = terms["game_id"]
            quantity, cap = terms.get("quantity"), terms.get("game_cap")
            if cap is not None:
                exposure = sum(
                    row.get("quantity", 0)
                    for row in [*pending.values(), *positions.values()]
                    if row["game_id"] == game
                )
                if (
                    type(quantity) is not int
                    or quantity <= 0
                    or exposure + quantity > cap
                ):
                    raise ValueError("Game exposure cap exceeded")
            return {"cash": -amount, "reserved": amount}, terms | {
                "amount": decimal_text(amount)
            }

        return self._post(
            "reserve:" + key, "reserve", key, at, [decimal_text(amount), terms], build
        )

    def release(self, key, at):
        def build(entries, balances, pending, positions):
            amount = Decimal(pending[key]["amount"])
            return {"cash": amount, "reserved": -amount}, {}

        return self._post("release:" + key, "release", key, at, None, build)

    def fill(self, key, quantity, price, fee, proof, at):
        if type(quantity) is not int or quantity <= 0:
            raise ValueError("Invalid fill quantity")
        price = _positive(price, "unit price", zero_allowed=True)
        fee = _positive(fee, "fill fee", zero_allowed=True)
        cost = price * quantity + fee
        if price > 1:
            raise ValueError("Invalid winner-contract price")

        def build(entries, balances, pending, positions):
            order = pending[key]
            budget = Decimal(order["amount"])
            if cost > budget or quantity > order.get("quantity", quantity):
                raise ValueError("Fill cost exceeds reserved cash")
            detail = order | {
                "quantity": quantity,
                "cost": decimal_text(cost),
                "price": decimal_text(price),
                "fee": decimal_text(fee),
                "proof": proof,
            }
            return {
                "cash": budget - cost,
                "reserved": -budget,
                "open_cost": cost,
            }, detail

        return self._post(
            "fill:" + key,
            "fill",
            key,
            at,
            [quantity, decimal_text(price), decimal_text(fee), proof],
            build,
        )

    def settle(self, key, revision, authority, outcome, proof, at):
        key_string(revision, "settlement revision")

        def build(entries, balances, pending, positions):
            position = positions[key]
            if authority != position["authority"] or outcome not in (
                "win",
                "loss",
                "refund",
            ):
                raise ValueError("Unverified settlement authority or outcome")
            cost = Decimal(position["cost"])
            if outcome == "refund" and position.get("void_terms") != "refund":
                raise ValueError("Unknown refund terms")
            payout = {
                "win": Decimal(position["quantity"]),
                "loss": ZERO,
                "refund": cost,
            }[outcome]
            old = position["settlement"]
            return {
                "cash": payout - Decimal(old["payout"]) if old else payout,
                "open_cost": ZERO if old else -cost,
                "realized": Decimal(old["payout"]) - payout if old else cost - payout,
            }, {
                "outcome": outcome,
                "authority": authority,
                "payout": decimal_text(payout),
                "proof": proof,
                "revision": revision,
                "reverses": old["revision"] if old else None,
            }

        return self._post(
            "settle:" + key + ":" + revision,
            "settle",
            key,
            at,
            [revision, authority, outcome, proof],
            build,
        )

    def report(self, through=None, *, game=None):
        if through is not None and (type(through) is not int or through < 0):
            raise ValueError("Invalid ledger cursor")
        with closing(self._connect()) as db:
            entries = self._entries(db, through)
        balances, pending, positions = _balance(entries)
        return {
            "account": self.account,
            "currency": "USD",
            "through_seq": entries[-1]["seq"] if entries else 0,
            "cash": decimal_text(balances["cash"] + balances["reserved"]),
            "reserved": decimal_text(balances["reserved"]),
            "open_cost": decimal_text(balances["open_cost"]),
            "realized_pnl": decimal_text(-balances["realized"]),
            "pending": {
                key: row
                for key, row in pending.items()
                if game is None or row["game_id"] == game
            },
            "positions": {
                key: row
                for key, row in positions.items()
                if game is None or row["game_id"] == game
            },
            "entries": entries,
        }
