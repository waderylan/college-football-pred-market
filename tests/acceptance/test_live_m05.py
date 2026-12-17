from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier, Thread

from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.sealing import seal
from satlab.domains.cfb.recording_demo import demo
from satlab.markets.ledger import Ledger

T = datetime(2026, 1, 1, 22, tzinfo=UTC)
TERMS = {
    "currency": "USD",
    "game_id": "g1",
    "authority": "venue",
    "contract": ["kalshi", "winner"],
    "void_terms": "refund",
}


def buy(ledger):
    ledger.fund("10", T)
    ledger.reserve("a", "2.95", TERMS, T)
    return ledger.fill("a", 3, ".58", ".03", {"fill_quote_id": 8}, T)


def test_live_cash_conservation(tmp_path):
    for outcome, cash, pnl in (("win", "11.23", "1.23"), ("loss", "8.23", "-1.77")):
        ledger = Ledger(tmp_path, outcome)
        buy(ledger)
        report = ledger.report()
        assert (report["cash"], report["reserved"], report["open_cost"]) == (
            "8.23",
            "0",
            "1.77",
        )
        ledger.settle(
            "a", "s1", "venue", outcome, {"event_seq": 9}, T + timedelta(seconds=1)
        )
        report = ledger.report()
        assert (report["cash"], report["open_cost"], report["realized_pnl"]) == (
            cash,
            "0",
            pnl,
        )


def test_live_settlement_revision(tmp_path):
    ledger = Ledger(tmp_path, "revisions")
    buy(ledger)
    assert ledger.report()["positions"]["a"]["settlement"] is None
    before = ledger.settle(
        "a", "first", "venue", "win", {"event_seq": 10}, T + timedelta(seconds=1)
    )
    revised_at = T + timedelta(seconds=2)
    after = ledger.settle(
        "a", "corrected", "venue", "refund", {"event_seq": 11}, revised_at
    )
    assert (
        ledger.settle(
            "a", "corrected", "venue", "refund", {"event_seq": 11}, revised_at
        )
        == after
    )
    report = ledger.report()
    assert report["cash"] == "10" and report["realized_pnl"] == "0"
    assert report["positions"]["a"]["settlement"]["reverses"] == "first"
    assert ledger.report(before)["cash"] == "11.23"


def test_live_portfolio_recovery(tmp_path):
    ledger = Ledger(tmp_path, "race")
    ledger.fund("10", T)
    barrier = Barrier(2)

    def attempt(order):
        client = Ledger(tmp_path, "race")
        barrier.wait()
        try:
            client.reserve(order, "7", TERMS | {"game_id": order}, T)
        except ValueError as error:
            assert "unreserved cash" in str(error)
            return None
        return order

    with ThreadPoolExecutor(max_workers=2) as workers:
        winners = [key for key in workers.map(attempt, ("a", "b")) if key]
    assert len(winners) == 1
    order = winners[0]
    recovered = Ledger(tmp_path, "race")
    assert recovered.report()["reserved"] == "7"
    first = recovered.fill(order, 3, ".58", ".03", {}, T)
    assert Ledger(tmp_path, "race").fill(order, 3, ".58", ".03", {}, T) == first
    recovered.reserve("pending", "2", TERMS, T)
    recovered.release("pending", T)
    assert recovered.report()["cash"] == "8.23"
    assert recovered.report()["reserved"] == "0"
    assert len(recovered.report()["positions"]) == 1


def test_live_portfolio_dashboard(tmp_path):
    demo(tmp_path, "portfolio-demo", scenario="portfolio")
    seal(tmp_path, "portfolio-demo")
    with lab.serve(lab.DemoLab(tmp_path), 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw, pw.chromium.launch() as browser:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}/#paper")
                page.get_by_label("Strategy").select_option("fixed_edge")
                page.get_by_role("button", name="Start simulation").click()
                expect(page.locator("#paperBalances")).to_contain_text("$11.23")
                expect(page.locator("#paperBalances")).to_contain_text("$1.23")
                cursor = page.get_by_label("Through ledger entry")
                current = cursor.input_value()
                cursor.fill(str(int(current) - 1))
                cursor.press("Tab")
                expect(page.locator("#paperBalances")).to_contain_text("$8.23")
                expect(page.locator("#paperBalances")).to_contain_text("$1.77")
                page.locator("#paperPositions summary").click()
                expect(
                    page.get_by_text("Awaiting a confirmed venue settlement")
                ).to_be_visible()
                expect(
                    page.get_by_text("Liquidation value unavailable")
                ).to_be_visible()
                page.get_by_role("button", name="Fill quote", exact=True).click()
                expect(page.locator("#paperProof")).to_contain_text(
                    "DEMO-FOOTBALL-HOME"
                )
                cursor.fill(current)
                cursor.press("Tab")
                expect(page.locator("#paperBalances")).to_contain_text("$11.23")
                page.locator("#paperPositions summary").click()
                page.get_by_role("button", name="Venue settlement", exact=True).click()
                expect(page.locator("#paperProof")).to_contain_text('"result": "yes"')
        finally:
            server.shutdown()
            worker.join()
