"""Local projections and persisted live forecasts over a committed recording prefix."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

from satlab.core.contracts import ContractError
from satlab.core.journal import Journal
from satlab.core.recording import listings, recording_id
from satlab.core.store import canonical_json, timestamp
from satlab.domains.cfb.play_summary import summarize_play


def now_utc():
    return datetime.now(UTC)


def _short(name):
    return "".join(word[0] for word in str(name).split() if word)[:4].upper()


def _display_game(payload):
    game = dict(payload)
    for side in ("home", "away"):
        game[side + "_name"] = game.get(side + "_name") or game[side + "_team"]
        game[side + "_abbr"] = game.get(side + "_abbr") or _short(game[side + "_name"])
    return game


def _team_id(side):
    value = side.get("team") if isinstance(side, dict) else None
    return str(value["id"]) if isinstance(value, dict) and value.get("id") else None


def _spot(point):
    if not isinstance(point, dict):
        return None
    value = point.get("yardLine")
    return value if type(value) is int and 0 <= value <= 100 else None


def _sequence(row):
    val = row.get("upstream_seq")
    return (
        int(val) if isinstance(val, str) and val.isdecimal() else 2**100,
        row["seq"],
    )


def _plays(events, game):
    """Adapt normalized receipt payloads to the common play summary contract."""
    rows = sorted((row for row in events if row["kind"] == "play"), key=_sequence)
    sides = {side: game.get(side + "_abbr") for side in ("home", "away")}
    previous = (None, None)
    result = []
    for n, event in enumerate(rows, 1):
        payload = event["payload"]
        start = payload.get("start") or {}
        end = payload.get("end") or {}
        act = payload.get("play_type") or "Play"
        official = (payload.get("home_score"), payload.get("away_score"))
        row = {
            "number": n,
            "play_id": payload["play_id"],
            "seq": event["seq"],
            "period": payload.get("period"),
            "clock": payload.get("clock"),
            "team_id": _team_id(start),
            "down": start.get("down"),
            "distance": start.get("distance"),
            "start": _spot(start),
            "end": _spot(end),
            "yards": payload.get("yards"),
            "text": payload.get("text") or "",
            "type": act,
            "home_win": None,
            "home_score": official[0],
            "away_score": official[1],
            "home_before": previous[0],
            "away_before": previous[1],
            "scoring": payload.get("scoring_play") is True,
            "turnover": payload.get("turnover") is True,
        }
        raw = {
            "start.team.id": _team_id(start),
            "end.team.id": _team_id(end),
            "isPenalty": payload.get("penalty"),
        }
        row["summary"] = summarize_play(raw, game, row, sides)
        previous = official
        result.append(row)
    return result


class LiveDashboard:
    def __init__(
        self,
        base,
        output=None,
        tables=None,
        *,
        demo=False,
        clock=now_utc,
        models=None,
        context_provider=None,
    ):
        self.base = Path(base)
        self.output = output
        self.tables = tables
        self.demo = demo
        self.clock = clock
        self.models = models
        self.context_provider = context_provider
        self._contexts = {}
        self._cohort = None
        self._lock = Lock()

    def _list_models(self, at):
        from satlab.domains.cfb.live import demo_models, load_live_models

        if self.models is None:
            with self._lock:
                if self.models is None:
                    self.models = (
                        demo_models()
                        if self.demo
                        else load_live_models(self.base, self.output, at=at)
                    )
        return self.models

    def _context(self, state, game, at):
        from satlab.domains.cfb import cohorts
        from satlab.domains.cfb.live import demo_context, rebuild_context

        if self.context_provider:
            return self.context_provider(state, game, at)
        if self.demo:
            return demo_context(state)
        if self.tables is None:
            return None
        kickoff = timestamp(game["kickoff"], "kickoff")
        if kickoff - timedelta(minutes=90) > at:
            return None
        key = (
            game["game_id"],
            game["season"],
            game["home_id"],
            game["away_id"],
            kickoff,
            game.get("neutral_site"),
        )
        with self._lock:
            if key not in self._contexts:
                if self._cohort is None:
                    self._cohort = cohorts.games(self.tables, self.base / "data")
                neutral = game.get("neutral_site")
                if type(neutral) is not bool:
                    return None
                self._contexts[key] = rebuild_context(
                    self.tables,
                    self._cohort,
                    season=game["season"],
                    game_id=int(game["game_id"]),
                    home_id=int(game["home_id"]),
                    away_id=int(game["away_id"]),
                    kickoff=kickoff,
                    neutral=neutral,
                )
            return self._contexts[key]

    def _when(self, status):
        if self.demo and status.get("latest_receipt"):
            return timestamp(status["latest_receipt"], "demo receipt") + timedelta(
                seconds=1
            )
        return self.clock()

    def games(self):
        games, recordings = {}, []
        for listed in listings(self.base):
            journal = Journal(self.base, listed["id"])
            at = self._when(listed)
            rows = journal.latest(
                kinds=("game", "game_state"), as_of=(at, listed["last_seq"])
            )
            current = {}
            for row in rows:
                key = row["game_id"]
                if key not in current or (row["kind"] == "game_state", row["seq"]) > (
                    current[key]["kind"] == "game_state",
                    current[key]["seq"],
                ):
                    current[key] = row
            recordings.append({"id": listed["id"], "state": listed["state"]})
            for row in current.values():
                item = _display_game(row["payload"])
                health = journal.packet_health("espn", row["game_id"], at=at)
                updated = (
                    health["received_at"]
                    if health and health["status"] == "ok"
                    else row["received_at"]
                )
                age = max(0, (at - timestamp(updated, "receipt")).total_seconds())
                if item["lifecycle"] in ("active", "halftime") and (
                    age > 15 or (health and health["status"] != "ok")
                ):
                    item["last_known_lifecycle"] = item["lifecycle"]
                    item["lifecycle"] = "unconfirmed"
                game_id = row["game_id"]
                if game_id not in games or updated > games[game_id]["updated_at"]:
                    games[game_id] = item | {
                        "recording_id": listed["id"],
                        "updated_at": updated,
                        "age_seconds": age,
                    }
        ordered = sorted(
            games.values(),
            key=lambda g: (
                g["lifecycle"] not in ("active", "halftime"),
                g.get("kickoff", ""),
                g["game_id"],
            ),
        )
        return {"games": ordered, "recordings": recordings, "timing_verified": False}

    def detail(
        self, recording, game_id, *, model_id=None, cursor=None, after=None, _retry=True
    ):
        from satlab.domains.cfb.live import forecast_live
        from satlab.domains.cfb.live_state import reduce_game

        if (
            not isinstance(game_id, str)
            or not game_id.isascii()
            or not game_id.isdecimal()
            or len(game_id) > 24
        ):
            raise ValueError("Invalid game ID")
        journal = Journal(self.base, recording_id(recording))
        status = journal.status()
        hi = status.get("last_seq", 0)
        if after is not None and (type(after) is not int or not 0 <= after <= hi):
            raise ValueError("Invalid polling cursor")
        if cursor is not None and (type(cursor) is not int or not 0 <= cursor <= hi):
            raise ValueError("Invalid recording cursor")
        at = self._when(status)
        if cursor is not None:
            hi = cursor
            seen = journal.events(as_of=(at, hi), game_id=game_id)
            if not seen:
                raise ValueError("Unknown game at the requested cursor")
            at = timestamp(seen[-1]["known_at"], "cursor time")
        boundary = (at, hi)
        events = journal.events(
            game_id=game_id, as_of=boundary, kinds=("game", "game_state", "play")
        )
        latest = journal.latest(
            game_id=game_id, as_of=boundary, kinds=("game", "game_state", "play")
        )
        game_rows = [row for row in latest if row["kind"] in ("game", "game_state")]
        if not game_rows:
            raise ValueError("Unknown game in this recording")
        game = _display_game(
            max(game_rows, key=lambda row: (row["kind"] == "game_state", row["seq"]))[
                "payload"
            ]
        )
        health = (
            journal.packet_health("espn", game_id, at=at) if cursor is None else None
        )
        received = (
            timestamp(health["received_at"], "receipt")
            if health and health["status"] == "ok"
            else None
        )
        state = reduce_game(
            events,
            game_id,
            at=at,
            latest_receipt=received,
            feed_reason=health["status"]
            if health and health["status"] != "ok"
            else None,
        )
        models = self._list_models(at if self.demo else self.clock())
        if model_id and all(pin.id != model_id for pin in models):
            raise ValueError("Unknown pinned forecast model")
        state_json = asdict(state)
        state_json["updated_at"] = (
            state.received_at.isoformat() if state.received_at else None
        )
        if state.received_at:
            state_json["age_seconds"] = max(0, (at - state.received_at).total_seconds())
        context_reason = "No compatible model context"
        try:
            ctx = self._context(state, game, at) if models else None
        except ContractError as exc:
            ctx, context_reason = None, exc.code
        forecast = {}
        for horizon in ("pregame", "presnap"):
            choices = tuple(pin for pin in models if pin.horizon == horizon)
            pin = next(
                (p for p in choices if p.id == model_id),
                choices[0] if choices else None,
            )
            if pin and ctx is not None:
                estimate = forecast_live(
                    state, pin, ctx, decision_at=at, decision_seq=hi
                )
                forecast[horizon] = self._save_forecast(
                    journal, game_id, estimate, at, cursor is not None
                )
                forecast[horizon]["retrospective"] = (
                    horizon == "pregame" and at >= timestamp(game["kickoff"], "kickoff")
                )
            else:
                forecast[horizon] = {
                    "probability": None,
                    "reason": context_reason,
                    "model_id": pin.id if pin else None,
                }
        if cursor is None:
            fresh = journal.latest(game_id=game_id, kinds=("game_state",))
            current = max((p["seq"] for p in fresh), default=0)
            if current > hi and _retry:
                return self.detail(
                    recording, game_id, model_id=model_id, after=after, _retry=False
                )
            if current > hi:
                for key, value in forecast.items():
                    forecast[key] = value | {
                        "probability": None,
                        "reason": "A newer game state arrived",
                    }
        return {
            "recording_id": recording,
            "cursor": hi,
            "changed": after is None or hi > after,
            "game": game,
            "state": state_json,
            "plays": _plays(latest, game),
            "pregame": forecast["pregame"],
            "in_game": forecast["presnap"],
            "models": [
                {"id": m.id, "name": m.id, "horizon": m.horizon} for m in models
            ],
            "timing_verified": False,
        }

    def _save_forecast(self, journal, game_id, estimate, at, historical):
        row = asdict(estimate)
        row["probability"] = row.pop("home_probability")
        row["produced_at"] = (at if self.demo else self.clock()).isoformat()
        if historical:
            row["replayed"] = True
            return row
        path = journal.path.with_name("forecasts.sqlite")
        if path.is_symlink():
            raise ValueError("Invalid forecast storage path")
        key = canonical_json(
            [
                game_id,
                estimate.horizon,
                estimate.model_digest,
                estimate.context_digest,
                estimate.feature_hash or estimate.state_seq,
                estimate.snap_id,
                estimate.snap_id,
                estimate.reason,
            ]
        )
        with sqlite3.connect(path, timeout=5) as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS forecasts (
                     key TEXT PRIMARY KEY, game_id TEXT NOT NULL, horizon TEXT NOT NULL,
                     model_id TEXT NOT NULL, probability REAL, decision_seq INTEGER NOT NULL,
                     body TEXT NOT NULL
                   )"""
            )
            db.execute(
                "INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,?,?,?)",
                (
                    key,
                    game_id,
                    estimate.horizon,
                    estimate.model_id,
                    estimate.home_probability,
                    estimate.decision_seq,
                    canonical_json(row),
                ),
            )
            row = json.loads(
                db.execute("SELECT body FROM forecasts WHERE key=?", (key,)).fetchone()[
                    0
                ]
            )
            if estimate.home_probability is None:
                prior = db.execute(
                    """SELECT body FROM forecasts WHERE game_id=? AND horizon=? AND model_id=?
                       AND probability IS NOT NULL AND decision_seq <= ? ORDER BY decision_seq DESC LIMIT 1""",
                    (
                        game_id,
                        estimate.horizon,
                        estimate.model_id,
                        estimate.decision_seq,
                    ),
                ).fetchone()
                row["last_valid"] = json.loads(prior[0]) if prior else None
        return row
