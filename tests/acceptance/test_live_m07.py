import json
from datetime import UTC, datetime, timedelta
from threading import Thread

import pytest
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.cloud_capture import (
    Capture,
    dry_run,
    import_capture,
    reserve_plan,
    stop_capture,
)
from satlab.core.cloud_storage import Changed
from satlab.core.journal import Event, Packet
from satlab.core.sealing import load
from satlab.domains.cfb.recording_demo import demo

START = datetime(2026, 12, 19, 0, 30, tzinfo=UTC)
PLAN = {
    "recording": "cloud-demo",
    "slate": "2026-12-18",
    "start": START,
    "end": START + timedelta(hours=6),
    "expires_at": START + timedelta(hours=7),
    "max_retries": 1,
    "allowance_usd": "3",
}


class Storage:
    """Fake just the cloud object boundary and its generation semantics."""

    def __init__(self):
        self.objects = {}
        self.generation = 0
        self.writes = []

    def get(self, name):
        return self.objects.get(name)

    def put(self, name, data, generation):
        existing = self.objects.get(name)
        if generation != (existing[1] if existing else 0):
            raise Changed(name)
        self.generation += 1
        self.objects[name] = (data, self.generation)
        self.writes.append(name)
        return self.generation

    def delete(self, name):
        self.objects.pop(name, None)


def _at(journal, number):
    at = START + timedelta(seconds=number)
    with journal.writer({"feed": "fixture"}) as writer:
        writer.record(
            Packet("espn", f"fixture-{number}", at, at, provenance="synthetic"),
            [Event("game_state", "g", {"play": number}, game_id="g")],
        )


def test_cloud_capture_resume(tmp_path):
    store = Storage()
    first = Capture(store, PLAN, "exec", 0, now=lambda: START)

    def interrupt(journal, on_cycle, checkpoint):
        assert on_cycle()
        assert not Capture(store, PLAN, "other", 0, now=lambda: START).acquire()
        _at(journal, 1)
        checkpoint()
        raise RuntimeError("interrupt after checkpoint")

    with pytest.raises(RuntimeError, match="after checkpoint"):
        first.run(interrupt)
    assert not any(path.endswith("/manifest.json") for path in store.objects)
    assert (
        import_capture(tmp_path, "cloud-demo", store)["status"]
        == "waiting for a completed recording"
    )

    def resume(journal, on_cycle, checkpoint):
        assert journal.status()["last_seq"] == 1
        assert journal.events()[0]["payload"] == {"play": 1}
        _at(journal, 2)

    capture = Capture(
        store, PLAN, "exec", 1, now=lambda: START + timedelta(seconds=3)
    ).run(resume)
    synced = import_capture(tmp_path, "cloud-demo", store)
    _, data = load(tmp_path, "cloud-demo", capture["snapshot"])
    assert [(row["seq"], row["payload"]["play"]) for row in data["events"]] == [
        (1, 1),
        (2, 2),
    ]
    assert synced["last_segment"] == 2
    assert sum("/checkpoints/" in path for path in store.writes) == 2
    assert sum("/checkpoints/" in path for path in store.objects) == 1
    assert store.writes[-2].endswith("/manifest.json")
    assert not Capture(store, PLAN, "later", 0, now=lambda: START).acquire()


def test_cloud_capture_limits():
    assert dry_run(PLAN)["timeout_seconds"] == 21_900
    assert dry_run(PLAN)["max_attempts"] == 2
    for parameters in (
        {"allowance_usd": "0.40"},
        {"expires_at": START + timedelta(hours=5)},
        {"max_retries": 2},
        {"end": START + timedelta(hours=8)},
    ):
        with pytest.raises(ValueError):
            dry_run(PLAN | parameters)
    store = Storage()
    assert not Capture(
        store, PLAN, "early", 0, now=lambda: START - timedelta(seconds=1)
    ).acquire()
    assert not Capture(store, PLAN, "late", 0, now=lambda: PLAN["end"]).acquire()
    assert not Capture(store, PLAN, "retry", 2, now=lambda: START).acquire()
    assert store.writes == []
    stop_capture(store, "cloud-demo")
    stop_capture(store, "cloud-demo")
    assert not Capture(store, PLAN, "stopped", 0, now=lambda: START).acquire()
    assert len(store.writes) == 1

    def successive(day):
        return PLAN | {
            "recording": f"slate-{day}",
            "slate": (START.date() + timedelta(days=day)).isoformat(),
            **{
                field: PLAN[field] + timedelta(days=day)
                for field in ("start", "end", "expires_at")
            },
        }

    # $1.50 shared plus $0.494 per six-hour slate fits 37 slates under $20.
    for i in range(37):
        reserve_plan(store, successive(i))
    assert len(reserve_plan(store, successive(0))["slates"]) == 37
    with pytest.raises(ValueError, match="overlaps"):
        reserve_plan(store, successive(1) | {"recording": "overlap"})
    with pytest.raises(ValueError, match="postseason schedule"):
        reserve_plan(store, successive(37))


def test_cloud_capture_dashboard(tmp_path):
    store = Storage()

    def fixture(journal, on_cycle, checkpoint):
        demo(journal.home, journal.id, scenario="replay")

    capture = Capture(store, PLAN, "exec", 0, now=lambda: START).run(fixture)
    bad = Storage()
    bad.objects = store.objects.copy()
    path = next(path for path in bad.objects if path.endswith(".parquet"))
    bad.objects[path] = (b"corrupt", 50)
    with pytest.raises(ValueError, match="checksum mismatch"):
        import_capture(tmp_path / "corrupt", "cloud-demo", bad)
    failed = json.loads(
        (tmp_path / "corrupt/cloud-captures/cloud-demo.json").read_bytes()
    )
    assert failed["status"] == "import failed"

    first = import_capture(tmp_path, "cloud-demo", store)
    second = import_capture(tmp_path, "cloud-demo", store)
    assert first["snapshot"] == second["snapshot"] == capture["snapshot"]
    assert first["last_receipt"] == second["last_receipt"]
    assert len(list((tmp_path / "recordings/cloud-demo/snapshots").iterdir())) == 1
    app = lab.DemoLab(tmp_path)
    with lab.serve(app, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw, pw.chromium.launch() as browser:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.get_by_role("button", name="Feed status").click()
                expect(
                    page.get_by_text("Cloud capture · cloud-demo · sealed")
                ).to_be_visible()
                expect(page.get_by_text("Last receipt", exact=False)).to_be_visible()
                expect(page.get_by_text("Last sync", exact=False)).to_be_visible()
                page.get_by_role("button", name="Close", exact=True).click()
                page.get_by_role("link", name="Games", exact=True).click()
                page.get_by_role("button", name="Replay", exact=True).click()
                page.locator("#replayRecording").select_option("0")
                page.locator("#replayGame").select_option("81000001")
                expect(page.locator("#replayScore")).to_contain_text("Example School 1")
        finally:
            server.shutdown()
            thread.join()
