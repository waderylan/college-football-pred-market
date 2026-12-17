"""Read-only replay projections for sealed football recordings."""

import re
from dataclasses import asdict
from pathlib import Path

from satlab.core.sealing import load
from satlab.core.store import timestamp
from satlab.core.timeline import Timeline, reduce_revisions
from satlab.domains.cfb.live import forecast_live
from satlab.domains.cfb.live_dashboard import _display_game, _plays
from satlab.domains.cfb.live_state import reduce_game


def recordings(home):
    directory = Path(home) / "recordings"
    if not directory.is_dir():
        return []
    return [
        {"recording": recording.name, "snapshot": folder.name}
        for recording in sorted(directory.iterdir())
        if recording.is_dir()
        and not recording.is_symlink()
        and (root := recording / "snapshots").is_dir()
        and not root.is_symlink()
        for folder in sorted(root.iterdir())
        if re.fullmatch("[0-9a-f]{64}", folder.name)
        and (folder / "manifest.json").is_file()
    ]


class FootballReplay:
    def __init__(self, home, recording, snapshot, dashboard):
        self.manifest, self.data = load(home, recording, snapshot)
        self.dashboard = dashboard
        self.recording = recording
        self.timeline = Timeline(tuple(self.data["events"]), reduce_revisions, {})
        self.index = {row["seq"]: row for row in self.data["events"]}

    def games(self):
        names = {}
        for item in self.data["events"]:
            if item["kind"] in ("game", "game_state") and not item["tombstone"]:
                names.setdefault(item["game_id"], _display_game(item["payload"]))
        return list(names.values())

    def frames(self, game):
        frames = [
            {"seq": ev["seq"], "known_at": ev["known_at"], "kind": ev["kind"]}
            for ev in self.data["events"]
            if ev["game_id"] == game
        ]
        for prediction in self.data["forecasts"]:
            if prediction["game_id"] != game or prediction["horizon"] != "presnap":
                continue
            ready = timestamp(prediction["produced_at"], "forecast ready")
            prefix = max(
                (
                    r["seq"]
                    for r in self.timeline.events
                    if timestamp(r["known_at"], "known_at") <= ready
                ),
                default=0,
            )
            if prefix >= prediction["decision_seq"]:
                frames.append(
                    {"seq": prefix, "known_at": ready.isoformat(), "kind": "forecast"}
                )
        frames.sort(key=lambda row: (timestamp(row["known_at"], "frame"), row["seq"]))
        first_view = next(
            (
                i
                for i, row in enumerate(frames)
                if row["kind"] in ("game", "game_state")
            ),
            len(frames),
        )
        return frames[first_view:]

    def view(self, game, seq, *, mode="recorded", model=None, at=None):
        if mode not in ("recorded", "what_if"):
            raise ValueError("Invalid replay mode")
        if seq not in self.index:
            raise ValueError("Unknown recording cursor")
        cursor = self.index[seq]
        boundary = timestamp(cursor["known_at"], "cursor")
        at = timestamp(at, "replay time") if at is not None else boundary
        if at < boundary:
            raise ValueError("Replay time is before the cursor is visible")
        # Use independent playback state per request. Historical viewers cannot
        # mutate a running recorder or each other's cursor.
        revised = self.timeline.seek(at, seq)
        visible = [
            row
            for row in revised.values()
            if row["game_id"] == game and not row["tombstone"]
        ]
        states = [e for e in visible if e["kind"] in ("game", "game_state")]
        if not states:
            raise ValueError("Game is unavailable at this cursor")
        identity = _display_game(
            max(states, key=lambda r: (r["kind"] == "game_state", r["seq"]))["payload"]
        )
        stream = [
            row
            for row in self.timeline.events
            if row["game_id"] == game
            and row["seq"] <= seq
            and timestamp(row["known_at"], "observation") <= at
        ]
        packets = [
            p
            for p in self.data["packets"]
            if p["source"] == "espn"
            and p["request_id"] == game
            and timestamp(p["ready_at"], "packet ready") <= at
            and (
                timestamp(p["ready_at"], "packet ready") < at
                or any(e["packet_id"] == p["packet_id"] for e in stream)
            )
        ]
        health = max(packets, key=lambda p: p["received_at"], default=None)
        state = reduce_game(
            stream,
            game,
            at=at,
            latest_receipt=timestamp(health["received_at"], "receipt")
            if health and health["status"] == "ok"
            else None,
            feed_reason=health["status"]
            if health and health["status"] != "ok"
            else None,
        )
        estimate = {
            "probability": None,
            "reason": "No forecast was recorded",
            "model_id": None,
        }
        models = []
        if mode == "recorded":
            fits = [
                f
                for f in self.data["forecasts"]
                if f["game_id"] == game
                and f["horizon"] == "presnap"
                and f["decision_seq"] <= seq
                and (not model or f["model_id"] == model)
                and timestamp(f["produced_at"], "forecast ready") <= at
            ]
            if fits:
                estimate = max(
                    fits, key=lambda f: (f["produced_at"], f["decision_seq"])
                )
                if state.reason or estimate.get("snap_id") != state.snap_id:
                    estimate = {
                        "probability": None,
                        "reason": state.reason or "No forecast for this snap",
                        "model_id": estimate["model_id"],
                    }
        else:
            models = [
                p
                for p in self.dashboard._list_models(self.dashboard.clock())
                if p.horizon == "presnap"
            ]
            pin = next((p for p in models if not model or p.id == model), None)
            ctx = self.dashboard._context(state, identity, at) if pin else None
            if pin and ctx:
                forecast = forecast_live(
                    state, pin, ctx, decision_at=at, decision_seq=seq
                )
                estimate = asdict(forecast)
                estimate["probability"] = estimate.pop("home_probability")
            else:
                estimate["reason"] = "No compatible frozen model or game context"
        books = []
        for row in sorted(visible, key=lambda r: (r["known_at"], r["seq"])):
            if row["kind"] != "book":
                continue
            payload = row["payload"]
            side = payload.get("yes", payload)
            bid = (side.get("bids") or [{}])[0].get("price")
            ask = (side.get("asks") or [{}])[0].get("price")
            books.append(
                {
                    "source": row["source"],
                    "contract": row["contract_id"],
                    "bid": bid,
                    "ask": ask,
                    "status": payload.get("status"),
                    "known_at": row["known_at"],
                }
            )
        return {
            "cursor": seq,
            "as_of": at,
            "mode": mode,
            "game": identity,
            "state": asdict(state),
            "plays": _plays(visible, identity),
            "books": books,
            "forecast": estimate,
            "models": [{"id": p.id, "name": p.id} for p in models],
        }
