"""Event-driven simulated fills against recorded public quotes."""

from dataclasses import dataclass
from datetime import timedelta
from decimal import ROUND_FLOOR, Decimal

from satlab.core.store import timestamp
from satlab.markets.contracts import Contract, decimal_value, probability
from satlab.markets.strategies import POLICIES, strategy_probability


@dataclass(frozen=True)
class Config:
    strategy: str = "no_action"
    size: int = 5
    fee: Decimal = Decimal(".01")
    threshold: Decimal = Decimal(".02")
    starting_cash: Decimal = Decimal(100)
    latency_seconds: int = 2
    wait_seconds: int = 5
    max_quote_age: int = 5
    game_cap: int = 5

    def __post_init__(self):
        if self.strategy not in POLICIES:
            raise ValueError("Unknown simulation strategy")
        for name in (
            "size",
            "latency_seconds",
            "wait_seconds",
            "max_quote_age",
            "game_cap",
        ):
            value = getattr(self, name)
            if (
                type(value) is not int
                or not (0 if name == "latency_seconds" else 1) <= value <= 10000
            ):
                raise ValueError("Invalid paper integer: " + name)
        for name in ("fee", "threshold"):
            object.__setattr__(self, name, probability(getattr(self, name), name))
        cash = decimal_value(self.starting_cash, "starting cash")
        if not cash.is_finite() or cash <= 0:
            raise ValueError("Invalid starting cash")
        object.__setattr__(self, "starting_cash", cash)


class Executor:
    """One counterfactual account. Apply only observations visible at its clock."""

    def __init__(self, config, accounting=None):
        self.config = config
        self.accounting = accounting
        self.cash = config.starting_cash
        self.reserved = Decimal(0)
        self.rows = []
        self._orders = {}
        self._seen = set()
        self._books = {}
        self._offers = {}
        self._game = {}
        self._filled = {}
        self.now = None

    def _tick(self, at):
        at = timestamp(at, "paper clock")
        if self.now is not None and at < self.now:
            raise ValueError("Paper clock moved backward")
        self.now = at
        for order in tuple(self._orders.values()):
            if at > order["deadline_at"]:
                self._close(order, "expired")
        return at

    def _close(self, order, reason):
        if self.accounting and not order["fill_size"]:
            self.accounting.release(order, self.now)
        self.reserved -= order["reserved"]
        self._orders.pop(order["id"], None)
        order["reason"] = reason

    def game_state(self, game, state, at):
        self._tick(at)
        self._game[game] = dict(state)
        for order in tuple(self._orders.values()):
            if (
                order["game_id"] == game
                and order["horizon"] == "presnap"
                and (
                    state.get("reason")
                    or state.get("lifecycle") != "active"
                    or state.get("period") not in (1, 2, 3, 4)
                    or state.get("snap_id") != order["snap_id"]
                    or state.get("state_seq") != order["state_seq"]
                    or state.get("digest") != order["state_digest"]
                )
            ):
                self._close(order, "game_state_changed")

    def _fresh(self, quote, now):
        return quote.get("source_at") is not None and all(
            timedelta(0)
            <= now - timestamp(quote[field], field)
            <= timedelta(seconds=self.config.max_quote_age)
            for field in ("source_at", "received_at")
        )

    def game(self, game):
        return self._game.get(game, {})

    def advance(self, at):
        self._tick(at)

    def invalidate(self, key, at, reason):
        self.book(key, {"status": reason}, at)

    def book(self, key, quote, at):
        at = self._tick(at)
        quote = dict(quote)
        self._books[key] = quote
        if quote.get("status") != "open" or not quote.get("offer_id"):
            for order in tuple(self._orders.values()):
                if order["contract"] == key:
                    self._close(order, quote.get("status") or "unknown_depth")
            return
        price = probability(quote["ask"], "ask")
        size = Decimal(str(quote["size"])) if quote.get("size") is not None else None
        if size is not None and (not size.is_finite() or size < 0):
            raise ValueError("Invalid displayed size")
        units = (
            int(size.to_integral_value(rounding=ROUND_FLOOR))
            if size is not None
            else None
        )
        offer = quote["offer_id"]
        _, used = self._offers.get(offer, (units, 0))
        # Identical snapshots never reset usage. Additional displayed size adds
        # only the increase. A resync retains consumed quantity in this account.
        if units is not None:
            self._offers[offer] = (units, used)
        for order in tuple(self._orders.values()):
            if order["contract"] != key or at < order["arrival_at"]:
                continue
            if not self._eligible(order, at):
                self._close(order, "forecast_expired")
                continue
            if not self._fresh(quote, at) or any(
                timestamp(quote[field], field) < order["arrival_at"]
                for field in ("source_at", "received_at")
            ):
                continue
            order["fill_quote_id"] = quote["quote_id"]
            order["fill_quote_source_at"] = quote["source_at"]
            order["fill_quote_received_at"] = quote["received_at"]
            if (
                price > order["limit_price"]
                or order["probability"]
                <= price + self.config.fee + self.config.threshold
            ):
                self._close(order, "price_moved")
                continue
            if units is None:
                self._close(order, "unknown_depth")
                continue
            _, used = self._offers[offer]
            n = min(
                order["size_requested"],
                units - used,
                self.config.game_cap - self._filled.get(order["game_id"], 0),
            )
            if n <= 0:
                self._close(order, "no_depth_or_cap")
                continue
            cost = (price + self.config.fee) * n
            if cost > self.cash:
                self._close(order, "cash_limit")
                continue
            self._offers[offer] = (units, used + n)
            self.cash -= cost
            self._filled[order["game_id"]] = self._filled.get(order["game_id"], 0) + n
            order.update(
                fill_size=n,
                cost=cost,
                fee=self.config.fee * n,
                fill_at=at,
                fill_price=price,
            )
            if self.accounting:
                self.accounting.fill(order, at)
            self._close(
                order, "partial_fill" if n < order["size_requested"] else "filled"
            )

    def _eligible(self, order, at):
        if order["horizon"] == "pregame":
            return at < order["kickoff"]
        state = self._game.get(order["game_id"], {})
        return (
            order["horizon"] == "presnap"
            and state.get("lifecycle") == "active"
            and state.get("period") in (1, 2, 3, 4)
            and not state.get("reason")
            and state.get("snap_id") == order["snap_id"]
            and state.get("state_seq") == order["state_seq"]
            and state.get("received_at") is not None
            and timedelta(0)
            <= at - timestamp(state["received_at"], "state receipt")
            <= timedelta(seconds=15)
            and at - order["decision_at"] <= timedelta(seconds=5)
        )

    def decide(self, contract, forecasts, at, *, horizon, qualified=True):
        at = self._tick(at)
        game = contract["game_id"]
        key = (contract["venue"], contract["contract_id"])
        state = self._game.get(game, {})
        snap = state.get("snap_id") if horizon == "presnap" else "pregame"
        event_key = (
            key,
            snap,
            tuple(sorted(f.get("model_digest") or "" for f in forecasts)),
        )
        if event_key in self._seen:
            return None
        self._seen.add(event_key)
        kickoff = timestamp(contract["kickoff"], "kickoff")
        row = {
            "id": len(self.rows) + 1,
            "game_id": game,
            "contract": key,
            "side": contract["side"],
            "horizon": horizon,
            "kickoff": kickoff,
            "snap_id": snap,
            "state_seq": state.get("state_seq"),
            "decision_at": at,
            "arrival_at": at + timedelta(seconds=self.config.latency_seconds),
            "forecast_digests": [f.get("model_digest") for f in forecasts],
            "size_requested": self.config.size,
            "fill_size": 0,
            "cost": Decimal(0),
            "fee": Decimal(0),
        }
        row["deadline_at"] = row["arrival_at"] + timedelta(
            seconds=self.config.wait_seconds
        )
        self.rows.append(row)
        try:
            terms = Contract(
                contract["contract_id"],
                contract["group_id"],
                contract["side"],
                contract["settlement_authority"],
                contract["venue"],
                contract["currency"],
                kickoff,
                period=contract["period"],
                line=contract.get("line"),
                overtime_policy=contract["overtime_policy"],
                push_terms=contract["push_terms"],
                void_terms=contract["void_terms"],
            )
        except (KeyError, ValueError):
            row["reason"] = "unsupported_contract"
            return row
        if not terms.is_winner or terms.currency != "USD":
            row["reason"] = "unsupported_contract"
            return row
        row["rule_digest"] = contract.get("rule_digest")
        row["state_digest"] = state.get("digest")
        row["terms"] = {
            "currency": terms.currency,
            "settlement_authority": terms.settlement_authority,
            "void_terms": terms.void_terms,
        }
        row["game_cap"] = self.config.game_cap
        if not qualified or (horizon == "presnap" and snap is None):
            row["reason"] = "timing_unqualified"
            return row
        if not self._eligible(row, at) or (
            horizon == "pregame" and row["arrival_at"] >= kickoff
        ):
            row["reason"] = "incompatible_game_state"
            return row
        if any(
            f.get("horizon") != horizon
            or f.get("game_id") != game
            or timestamp(f["produced_at"], "forecast production") > at
            for f in forecasts
        ):
            row["reason"] = "incompatible_forecast"
            return row
        p, reason = strategy_probability(
            self.config.strategy, forecasts, contract["side"]
        )
        quote = self._books.get(key)
        if (
            reason
            or quote is None
            or quote.get("status") != "open"
            or not self._fresh(quote, at)
        ):
            row["reason"] = reason or "no_fresh_quote"
            return row
        ask = probability(quote["ask"], "ask")
        row.update(
            probability=p,
            limit_price=ask,
            decision_quote_id=quote["quote_id"],
            decision_quote_source_at=quote["source_at"],
            decision_quote_received_at=quote["received_at"],
        )
        if p <= ask + self.config.fee + self.config.threshold:
            row["reason"] = "insufficient_edge"
            return row
        reserve = (ask + self.config.fee) * row["size_requested"]
        if reserve > self.cash - self.reserved:
            row["reason"] = "cash_limit"
            return row
        pending = sum(
            r["size_requested"] for r in self._orders.values() if r["game_id"] == game
        )
        if (
            pending + self.config.size + self._filled.get(game, 0)
            > self.config.game_cap
        ):
            row["reason"] = "game_cap"
            return row
        self.reserved += reserve
        row.update(reserved=reserve, reason="pending")
        if self.accounting:
            self.accounting.reserve(row, at)
        self._orders[row["id"]] = row
        return row

    def stop(self, at):
        self._tick(at)
        for order in tuple(self._orders.values()):
            self._close(order, "stopped")

    def finish(self, at):
        self._tick(at)
        for order in tuple(self._orders.values()):
            self._close(order, "recording_ended")

    def result(self):
        return {"cash": self.cash, "reserved": self.reserved, "decisions": self.rows}
