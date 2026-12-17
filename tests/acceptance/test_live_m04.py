from datetime import UTC, datetime, timedelta
from decimal import Decimal
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.sealing import seal
from satlab.domains.cfb.recording_demo import demo
from satlab.markets.execution import Config, Executor

T = datetime(2026, 1, 1, 18, tzinfo=UTC)
KEY = ("test", "winner")
CONTRACT = {
    "game_id": "a",
    "contract_id": "winner",
    "venue": "test",
    "side": "home",
    "kickoff": T - timedelta(hours=1),
    "period": "full_game",
    "overtime_policy": "include",
    "push_terms": "none",
    "void_terms": "refund",
    "currency": "USD",
    "settlement_authority": "Fixture",
    "group_id": "event",
}
SNAP = {
    "lifecycle": "active",
    "period": 1,
    "snap_id": "snap-a",
    "state_seq": 1,
    "received_at": T,
    "reason": None,
}


def quote(sim, seconds, *, ask=".58", size="3", status="open", source=None):
    at = T + timedelta(seconds=seconds)
    sim.book(
        KEY,
        {
            "quote_id": f"q{seconds}",
            "ask": ask,
            "size": size,
            "status": status,
            "offer_id": "offer",
            "source_at": at if source is None else T + timedelta(seconds=source),
            "received_at": at,
        },
        at,
    )


def decision(sim, seconds=0, *, contract=CONTRACT, horizon="presnap", game="a"):
    now = T + timedelta(seconds=seconds)
    return sim.decide(
        contract,
        [
            {
                "game_id": game,
                "horizon": horizon,
                "model_digest": "fit",
                "produced_at": now,
                "probability": ".66",
            }
        ],
        now,
        horizon=horizon,
    )


def executor(**overrides):
    model = Executor(Config(strategy="fixed_edge", **overrides))
    model.game_state("a", SNAP, T)
    quote(model, 0, size="5")
    return model


def test_live_paper_horizons():
    m = executor()
    row = decision(m)
    quote(m, 2)
    assert row["fill_size"] == 3
    m = executor()
    row = decision(
        m, contract=CONTRACT | {"kickoff": T + timedelta(seconds=2)}, horizon="pregame"
    )
    assert row["fill_size"] == 0 and row["reason"] == "incompatible_game_state"
    for change in ({"period": 5}, {"reason": "stale_response"}):
        m = executor()
        m.game_state("a", SNAP | change, T)
        assert decision(m)["reason"] == "incompatible_game_state"
    assert decision(executor(), game="other")["reason"] == "incompatible_forecast"
    assert (
        decision(executor(), contract=CONTRACT | {"side": "other"})["reason"]
        == "unsupported_contract"
    )


def test_live_paper_arrival():
    m = executor()
    row = decision(m)
    quote(m, 2, source=1)
    assert row["reason"] == "pending"
    quote(m, 3)
    assert row["fill_size"] == 3 and row["cost"] == Decimal("1.77")
    m = executor()
    row = decision(m)
    quote(m, 2, ask=".59")
    quote(m, 3, ask=".56")
    assert row["fill_size"] == 0 and row["reason"] == "price_moved"
    m = executor()
    row = decision(m)
    quote(m, 1, status="suspended")
    quote(m, 3)
    assert row["reason"] == "suspended" and m.reserved == 0


def test_live_paper_depth():
    m = executor(game_cap=10)
    first = decision(m)
    quote(m, 2)
    assert first["fill_size"] == 3 and decision(m, 2) is None
    m.game_state(
        "a",
        SNAP
        | {
            "snap_id": "snap-b",
            "state_seq": 2,
            "received_at": T + timedelta(seconds=3),
        },
        T + timedelta(seconds=3),
    )
    quote(m, 3, size="5")
    next_row = decision(m, 3)
    quote(m, 5, size="5")
    assert next_row["fill_size"] == 2
    m = executor(game_cap=10)
    independent = decision(m)
    quote(m, 2, size="5")
    assert independent["fill_size"] == 5


def test_live_paper_dashboard(tmp_path):
    demo(tmp_path, "paper-demo", scenario="paper")
    seal(tmp_path, "paper-demo")
    app = lab.DemoLab(tmp_path)
    app.recordings.start()
    with lab.serve(app, 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw, pw.chromium.launch() as browser:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}/#paper")
                expect(page.get_by_text("Fixture winner", exact=True)).to_be_visible()
                start = page.get_by_role("button", name="Start simulation")
                stop = page.get_by_role("button", name="Stop simulation")
                page.get_by_label("Strategy").select_option("fixed_edge")
                start.click()
                page.get_by_label("Strategy").select_option("no_action")
                expect(page.locator("#paperStatus")).to_have_text(
                    "Simulation complete."
                )
                fill = page.get_by_text("partial fill", exact=False)
                fill.click()
                expect(page.locator("#paperResult")).to_contain_text("$1.77")
                expect(page.locator("#paperResult")).to_contain_text(
                    "fixture-winner-v1"
                )

                start.click()
                expect(page.locator("#paperResult")).to_contain_text(
                    "strategy no action"
                )
                page.get_by_label("Strategy").select_option("fixed_edge")
                start.click()
                stop.click()
                expect(page.locator("#paperStatus")).to_have_text("Simulation stopped.")
                expect(page.locator("#paperResult")).to_contain_text("Reserved $0.00")
                assert any(
                    item["running"] for item in app.recordings.status()["sessions"]
                )
        finally:
            for row in app.recordings.status()["sessions"]:
                if row["running"]:
                    app.recordings.stop(row["id"])
            server.shutdown()
            worker.join()
