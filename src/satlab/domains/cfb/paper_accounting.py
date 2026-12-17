"""Map sealed replay decisions and venue settlement evidence onto ledger operations."""

from satlab.core.store import timestamp


class PaperAccounting:
    def __init__(self, ledger):
        self.ledger = ledger
        self.filled = {}
        self.unresolved = {}

    def begin(self, cash, at):
        self.ledger.fund(cash, at)

    def reserve(self, order, at):
        terms = order["terms"]
        self.ledger.reserve(
            str(order["id"]),
            order["reserved"],
            {
                "currency": terms["currency"],
                "game_id": order["game_id"],
                "contract": list(order["contract"]),
                "authority": terms["settlement_authority"],
                "void_terms": terms["void_terms"],
                "rule_digest": order["rule_digest"],
                "quantity": order["size_requested"],
                "game_cap": order["game_cap"],
            },
            at,
        )

    def release(self, order, at):
        self.ledger.release(str(order["id"]), at)

    def fill(self, order, at):
        key = str(order["id"])
        proof = {
            field: order.get(field)
            for field in (
                "snap_id",
                "state_seq",
                "state_digest",
                "decision_quote_id",
                "fill_quote_id",
                "forecast_digests",
                "decision_at",
                "arrival_at",
                "rule_digest",
            )
        }
        self.ledger.fill(
            key, order["fill_size"], order["fill_price"], order["fee"], proof, at
        )
        self.filled[key] = dict(order)

    def settlement(self, action, current_contract, at):
        identity = action["source"], action["contract_id"]
        for key, order in self.filled.items():
            if order["contract"] != identity:
                continue
            terms = order["terms"]
            if (
                action["game_id"] != order["game_id"]
                or action["tombstone"]
                or current_contract is None
                or current_contract["rule_digest"] != order["rule_digest"]
                or (
                    action.get("event_at")
                    and timestamp(action["event_at"], "settlement time") > at
                )
            ):
                self.unresolved[key] = (
                    "Venue settlement does not match the pinned contract"
                )
                continue
            body = action["payload"]
            result = body.get("result")
            mapping = {"yes": "win", "no": "loss", "void": "refund", "refund": "refund"}
            outcome = mapping.get(result)
            value = body.get("settlement_value")
            if (
                body.get("status") not in {"finalized", "settled"}
                or outcome is None
                or (
                    (outcome == "win" and value not in (None, "1"))
                    or (outcome == "loss" and value not in (None, "0"))
                )
            ):
                self.unresolved[key] = "Venue outcome or payout remains unconfirmed"
                continue
            self.ledger.settle(
                key,
                action["digest"],
                terms["settlement_authority"],
                outcome,
                {
                    "event_seq": action["seq"],
                    "venue": action["source"],
                    "effective_at": action["event_at"],
                    "available_at": action["known_at"],
                },
                at,
            )
            self.unresolved.pop(key, None)

    def report(self):
        report = self.ledger.report()
        for key, row in report["positions"].items():
            row["settlement_reason"] = self.unresolved.get(key)
            if row["settlement"] is None and not row["settlement_reason"]:
                row["settlement_reason"] = "Awaiting a confirmed venue settlement"
        return report
