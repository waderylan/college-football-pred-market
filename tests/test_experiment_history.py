import json
from threading import Event, Thread

import pytest
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.sealing import seal
from satlab.domains.cfb.paper_experiment import (
    comparison_history,
    experiment,
    saved_comparison,
)
from satlab.domains.cfb.paper_jobs import PaperJobs
from satlab.domains.cfb.recording_demo import PAPER_MODEL, demo


@pytest.fixture
def completed(tmp_path):
    demo(tmp_path, "demo01", scenario="experiment")
    snapshot = seal(tmp_path, "demo01")
    spec = {
        "snapshots": [{"recording": "demo01", "snapshot": snapshot["snapshot"]}],
        "models": [PAPER_MODEL],
        "policies": [{"strategy": "fixed_edge", "starting_cash": "10"}],
        "split": {
            "development_games": [],
            "test_start": "2026-01-01T00:00:00Z",
            "test_end": "2026-01-02T00:00:00Z",
        },
        "seed": 42,
        "metrics": ["brier", "log_loss"],
    }
    result = experiment(tmp_path, spec)
    assert result["status"] == "complete"
    return result


def test_saved_experiment_history(tmp_path, completed):
    history = comparison_history(tmp_path)
    assert history["unavailable"] == 0
    assert [(item["id"], item["completed"]) for item in history["comparisons"]] == [
        (completed["id"], 1)
    ]
    variant = completed["runs"][0]["result"]["id"]
    assert (
        saved_comparison(tmp_path, completed["id"])["runs"][0]["result"]["realized_pnl"]
        == "1.23"
    )
    with pytest.raises(ValueError, match="Invalid saved comparison"):
        saved_comparison(tmp_path, variant)
    path = tmp_path / "paper-experiments" / (variant + ".json")
    stored = json.loads(path.read_bytes())
    stored["result"]["realized_pnl"] = "1000"
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        saved_comparison(tmp_path, completed["id"])


def test_saved_experiment_history_dashboard(tmp_path, completed, monkeypatch):
    entered, release = Event(), Event()
    original = PaperJobs.models

    def slow_models(self, *args):
        entered.set()
        assert release.wait(timeout=10)
        return original(self, *args)

    monkeypatch.setattr(PaperJobs, "models", slow_models)
    with lab.serve(lab.DemoLab(tmp_path), 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw, pw.chromium.launch() as browser:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}/#paper")
                assert entered.wait(timeout=10)
                page.get_by_role("button", name="Saved results").click()
                release.set()
                expect(page.get_by_label("Saved comparison")).to_have_value(
                    completed["id"]
                )
                row = page.locator("#experimentResults summary").filter(
                    has_text="Fixture winner"
                )
                expect(row).to_contain_text("$1.23")
                page.reload()
                expect(row).to_contain_text("$1.23")
                row.click()
                expect(
                    page.get_by_role("cell", name="Brier score", exact=True)
                ).to_have_count(2)
                page.get_by_role("button", name="Exact book").click()
                expect(page.locator("#experimentProof")).to_contain_text(
                    "DEMO-FOOTBALL-HOME"
                )
        finally:
            release.set()
            server.shutdown()
            worker.join()
