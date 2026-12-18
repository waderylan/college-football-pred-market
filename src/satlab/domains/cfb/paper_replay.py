"""Replay winner-model decisions on the same clock as the sealed observation prefix."""

from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256

import yaml

from satlab.core.sealing import load
from satlab.core.store import canonical_json, timestamp
from satlab.domains.cfb.live_state import reduce_game
from satlab.markets.contracts import decimal_text
from satlab.markets.execution import Config


def plain(value):
    if isinstance(value, Decimal):
        return decimal_text(value)
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def digest(value):
    return sha256(canonical_json(plain(value)).encode()).hexdigest()


def config_spec(spec):
    if not isinstance(spec, dict) or set(spec) - {
        "models",
        "game",
        "execution",
        "fee_basis",
    }:
        raise ValueError("Invalid paper configuration")
    models = spec.get("models")
    if (
        not isinstance(models, list)
        or not 1 <= len(models) <= 2
        or any(not isinstance(model, str) or not model for model in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("Select one or two distinct recorded model digests")
    if spec.get("fee_basis") != "hypothetical":
        raise ValueError("Select an explicit hypothetical flat fee")
    game = spec.get("game")
    if game is not None and (not isinstance(game, str) or not game):
        raise ValueError("Invalid game filter")
    execution = spec.get("execution", {})
    if not isinstance(execution, dict) or set(execution) - set(
        Config.__dataclass_fields__
    ):
        raise ValueError("Invalid execution configuration")
    config = Config(**execution)
    if (config.strategy == "agreement" and len(models) != 2) or (
        config.strategy == "fixed_edge" and len(models) != 1
    ):
        raise ValueError("Select one model for fixed edge or two for agreement")
    return {
        "models": sorted(models),
        "game": game,
        "fee_basis": "hypothetical",
        "execution": plain(asdict(config)),
    }


def read_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def market_support(events, rows):
    """Use the recorded midpoint only when both displayed sides are current."""
    matches, books, statuses = {}, {}, {}
    events = iter(sorted(events, key=lambda event: (event["known_at"], event["seq"])))
    event = next(events, None)
    for row in sorted(rows, key=lambda row: (row["at"], row["row_id"])):
        while event and event["known_at"] <= row["at"]:
            key = event["source"], event["contract_id"]
            kind, body = event["kind"], event["payload"]
            if kind == "market_match":
                matches[key] = (
                    None if event["tombstone"] or body.get("capture_only") else event
                )
                books.pop(key, None)
            elif kind == "book":
                books[key] = None if event["tombstone"] else event
            elif kind == "market_status":
                statuses[key] = "closed" if event["tombstone"] else body["status"]
                if statuses[key] != "open":
                    books.pop(key, None)
            event = next(events, None)
        at = timestamp(row["at"], "market reference")
        row["market_probability"] = None
        row["market_quote_id"] = None
        row["market_ask"] = None
        row["market_side"] = None
        for key, matched in sorted(matches.items()):
            if (
                matched is None
                or matched["game_id"] != row["group_id"]
                or statuses.get(key, "open") != "open"
            ):
                continue
            book = books.get(key)
            if not book or book["payload"].get("status") != "open":
                continue
            source = book["event_at"] or book["published_at"]
            if source is None or any(
                not timedelta(0)
                <= at - timestamp(value, "quote clock")
                <= timedelta(seconds=5)
                for value in (source, book["received_at"])
            ):
                continue
            levels = book["payload"].get("yes", book["payload"])
            bids, asks = levels.get("bids"), levels.get("asks")
            if not asks:
                continue
            row["market_quote_id"] = book["seq"]
            row["market_ask"] = asks[0]["price"]
            row["market_side"] = matched["payload"]["side"]
            if bids:
                middle = (Decimal(bids[0]["price"]) + Decimal(asks[0]["price"])) / 2
                row["market_probability"] = float(
                    middle if matched["payload"]["side"] == "home" else 1 - middle
                )
                break


def model_cards(data):
    cards = {
        row["model_digest"]: {
            "digest": row["model_digest"],
            "name": row["model_id"],
            "task": "Winner",
            "horizons": sorted(
                {
                    forecast["horizon"]
                    for forecast in data["forecasts"]
                    if forecast.get("model_digest") == row["model_digest"]
                }
            ),
            "training_period": row.get("training_period")
            or ", ".join(map(str, row.get("train_seasons") or []))
            or "Unavailable in recorded forecast",
            "inputs": row.get("inputs") or row.get("features") or row.get("horizon"),
        }
        for row in data["forecasts"]
        if row.get("model_digest") and row.get("model_id")
    }
    visible_by_seq = {event["seq"]: event["known_at"] for event in data["events"]}
    rows = [
        {
            "row_id": f"{row['model_digest']}:{row['decision_seq']}",
            "model": row["model_digest"],
            "group_id": row["game_id"],
            "at": max(row["produced_at"], visible_by_seq[row["decision_seq"]]),
            "probability": row["probability"],
        }
        for row in data["forecasts"]
        if row.get("model_digest") in cards and row.get("probability") is not None
    ]
    market_support(data["events"], rows)
    for row in sorted(rows, key=lambda row: (row["at"], row["row_id"])):
        if row["market_ask"] is not None:
            cards[row["model"]]["preview"] = row
    return list(cards.values())


def _quote(event, status):
    body = event["payload"]
    levels = body.get("yes", body).get("asks") or []
    level = levels[0] if levels else {}
    price = level.get("price")
    return {
        "quote_id": event["seq"],
        "ask": price,
        "size": level.get("size"),
        "status": (status if status != "open" else body.get("status", "open"))
        if price is not None
        else "unknown_depth",
        "offer_id": (
            event["source"],
            level.get("offer_id") or event["contract_id"],
            price,
        )
        if price is not None
        else None,
        "source_at": event["event_at"] or event["published_at"],
        "received_at": event["received_at"],
    }


def _prediction_groups(data, models, game):
    groups = defaultdict(dict)
    for row in data["forecasts"]:
        if row.get("model_digest") in models and (
            game is None or row["game_id"] == game
        ):
            group = groups[
                (
                    row["game_id"],
                    row["horizon"],
                    row.get("snap_id"),
                    row.get("state_seq"),
                )
            ]
            previous = group.get(row["model_digest"])
            if previous is None or row["produced_at"] < previous["produced_at"]:
                group[row["model_digest"]] = row
    seq_times = {event["seq"]: event["known_at"] for event in data["events"]}
    for key, group in groups.items():
        at = max(
            max(
                row.get("decision_ready_at", row["produced_at"]),
                seq_times[row["decision_seq"]],
            )
            for row in group.values()
        )
        yield at, 2, str(key), list(group.values())


def replay(data, spec, sim, *, cancel=None, paced=False):
    contracts, statuses, football = {}, {}, defaultdict(list)
    actions = [(event["known_at"], 0, event["seq"], event) for event in data["events"]]
    packets = {row["packet_id"]: row for row in data["packets"]}
    for issue in data["issues"]:
        packet = packets[issue["packet_id"]]
        actions.append(
            (
                packet["ready_at"],
                1,
                issue["issue_id"],
                issue | {"source": packet["source"]},
            )
        )
    actions.extend(_prediction_groups(data, spec["models"], spec["game"]))
    interval = min(0.12, 3 / max(len(actions), 1))
    last_event = max(
        (timestamp(row["known_at"], "known_at") for row in data["events"]), default=None
    )
    if actions and sim.accounting:
        first = min(timestamp(row[0], "paper clock") for row in actions)
        sim.accounting.begin(sim.config.starting_cash, first)
    for at, kind, _, action in sorted(
        actions, key=lambda row: (timestamp(row[0], "replay clock"), row[1], row[2])
    ):
        at = timestamp(at, "replay clock")
        if cancel and (cancel.wait(interval) if paced else cancel.is_set()):
            if sim.now is not None:
                sim.stop(sim.now)
            break
        if kind == 2:
            pred = action[0]
            horizon, game_id = pred["horizon"], pred["game_id"]
            for contract in contracts.values():
                if contract["game_id"] != game_id:
                    continue
                state = sim.game(game_id)
                qualified = horizon == "pregame" or all(
                    row.get("snap_id") == state.get("snap_id")
                    and row.get("state_seq") == state.get("state_seq")
                    for row in action
                )
                sim.decide(contract, action, at, horizon=horizon, qualified=qualified)
            continue
        game_id = action.get("game_id")
        key = action["source"], action.get("contract_id")
        if kind == 1:
            if action["source"] == "espn":
                for game in [game_id] if game_id else football:
                    sim.game_state(
                        game, sim.game(game) | {"reason": action["reason"]}, at
                    )
            elif action["source"] in ("kalshi", "polymarket"):
                for market in contracts:
                    if market[0] == key[0] and (key[1] is None or market[1] == key[1]):
                        sim.invalidate(market, at, "book_feed_gap")
            continue
        if action["source"] == "espn" and game_id is not None:
            football[game_id].append(action)
            if action["kind"] in {"game", "game_state", "play"}:
                state = asdict(reduce_game(football[game_id], game_id, at=at))
                sim.game_state(
                    game_id,
                    state | {"state_seq": state["seq"], "digest": digest(state)},
                    at,
                )
        elif action["kind"] == "market_match":
            if key in contracts and contracts[key]["rule_digest"] != action["digest"]:
                sim.invalidate(key, at, "market_mapping_revised")
            if action["tombstone"] or action["payload"].get("capture_only"):
                contracts.pop(key, None)
            else:
                contracts[key] = action["payload"] | {
                    "game_id": game_id,
                    "contract_id": key[1],
                    "rule_digest": action["digest"],
                }
        elif action["kind"] == "market_status":
            statuses[key] = (
                "closed" if action["tombstone"] else action["payload"]["status"]
            )
            if statuses[key] != "open":
                sim.invalidate(key, at, statuses[key])
        elif action["kind"] == "book" and key in contracts:
            if action["tombstone"]:
                sim.invalidate(key, at, "book_reset")
            else:
                sim.book(key, _quote(action, statuses.get(key, "open")), at)
        elif action["kind"] == "settlement" and sim.accounting:
            sim.advance(at)
            sim.accounting.settlement(action, contracts.get(key), at)
    else:
        if sim.now is not None:
            sim.finish(max(sim.now, last_event or sim.now) + timedelta(seconds=1))
    return plain(sim.result())


def run(home, recording, snapshot, spec, *, cancel=None, paced=False, account_id=None):
    from satlab.domains.cfb.paper_accounting import PaperAccounting
    from satlab.markets.execution import Executor
    from satlab.markets.ledger import Ledger

    pins = config_spec(spec)
    manifest, data = load(home, recording, snapshot)
    cards = model_cards(data)
    if not set(pins["models"]) <= {row["digest"] for row in cards}:
        raise ValueError("The selected model is unavailable in this sealed recording")
    inputs = {
        "recording": recording,
        "snapshot": snapshot,
        "config": pins,
        "policy_version": 1,
    }
    key = digest(inputs)
    accounting = PaperAccounting(Ledger(home, account_id or key))
    sim = Executor(Config(**pins["execution"]), accounting)
    result = replay(data, pins, sim, cancel=cancel, paced=paced)
    portfolio = accounting.report()
    return result | {
        "id": key,
        "cash": portfolio["cash"],
        "reserved": portfolio["reserved"],
        "portfolio": portfolio,
        "inputs": inputs,
        "simulated": True,
        "cancelled": bool(cancel and cancel.is_set()),
        "through_seq": manifest["last_seq"],
    }
