import json
import os
import subprocess
import sys
from threading import Event, Thread

import pytest
import yaml
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.sealing import seal
from satlab.domains.cfb.paper_experiment import experiment, inspect
from satlab.domains.cfb.recording_demo import PAPER_MODEL, demo


def fixture(home):
    demo(home, "demo01", scenario="experiment")
    manifest = seal(home, "demo01")
    return {
        "snapshots": [{"recording": "demo01", "snapshot": manifest["snapshot"]}],
        "models": [PAPER_MODEL, "fixture-winner-v2"],
        "policies": [
            {"strategy": "fixed_edge", "starting_cash": "10"},
            {"strategy": "no_action", "starting_cash": "10"},
        ],
        "split": {
            "development_games": [],
            "test_start": "2026-01-01T00:00:00Z",
            "test_end": "2026-01-02T00:00:00Z",
        },
        "seed": 42,
        "metrics": ["brier", "log_loss"],
    }


def results(body):
    assert body["status"] == "complete", body["runs"]
    return [entry["result"] for entry in body["runs"]]


def test_live_experiment_alignment(tmp_path):
    spec = fixture(tmp_path)
    assert inspect(tmp_path, spec)["run_count"] == 4
    rows = results(experiment(tmp_path, spec))
    coverage = {tuple(row["coverage"]["games"]) for row in rows}
    assert len(coverage) == 1
    assert all(row["coverage"]["decisions"] == 2 for row in rows)
    assert all("81000002" in row["coverage"]["unquoted_games"] for row in rows)
    assert all(row["forecast_scores"]["pregame"]["brier"]["challenger"] for row in rows)
    assert not any(
        order["game_id"] == "81000002" for row in rows for order in row["timeline"]
    )
    bad = spec | {"split": spec["split"] | {"development_games": ["81000001"]}}
    with pytest.raises(ValueError, match="overlaps"):
        inspect(tmp_path, bad)


def test_live_experiment_sensitivity(tmp_path):
    spec = fixture(tmp_path)
    base = spec["policies"][0]
    spec["models"] = [PAPER_MODEL]
    spec["policies"] = [
        base,
        base | {"latency_seconds": 3, "wait_seconds": 1},
        base | {"fee": ".07"},
    ]
    variants = results(experiment(tmp_path, spec))
    by_fee = {
        row["config"]["execution"]["fee"]: row
        for row in variants
        if row["config"]["execution"]["latency_seconds"] == 2
    }
    assert by_fee["0.01"]["realized_pnl"] == "1.23"
    assert by_fee["0.07"]["filled_orders"] == 0
    late = next(
        row for row in variants if row["config"]["execution"]["latency_seconds"] == 3
    )
    assert late["filled_orders"] == 0 and late["reasons"] == {"expired": 1}
    assert len({row["hashes"]["scores"] for row in variants}) == 1
    assert len({row["hashes"]["ledger"] for row in variants}) == 3


def test_live_experiment_reproduction(tmp_path, monkeypatch):
    import satlab.domains.cfb.paper_experiment as module

    spec = fixture(tmp_path)
    stop = Event()
    pure = module._run_variant

    def interrupt(*args, **kwargs):
        if args[-1] is stop and not stop.is_set():
            result = pure(*args[:-1], None, **kwargs)
            stop.set()
            return result
        return pure(*args, **kwargs)

    monkeypatch.setattr(module, "_run_variant", interrupt)
    skipped = experiment(tmp_path, spec, cancel=stop, workers=1)
    assert skipped["status"] == "cancelled"
    assert sum(row["status"] == "complete" for row in skipped["runs"]) == 1
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")

    def cli(*args):
        output = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "from satlab.cli import main; raise SystemExit(main())",
                "paper",
                *args,
            ],
            env=os.environ | {"SATLAB_HOME": str(tmp_path)},
            text=True,
        )
        return json.loads(output)

    done = cli("experiment", "--config", str(path))
    assert done["id"] == skipped["id"] and len(results(done)) == 4
    assert cli("verify", "--run", done["id"])["verified"]
    assert inspect(tmp_path, spec | {"seed": 91})["id"] != done["id"]
    from satlab.core.tracking import Tracker

    assert len(Tracker(tmp_path).attempts(done["id"])) == 4


def test_live_experiment_dashboard(tmp_path):
    spec = fixture(tmp_path)
    with lab.serve(lab.DemoLab(tmp_path), 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw, pw.chromium.launch() as browser:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                expect(
                    page.get_by_role("heading", name="Research workspace")
                ).to_be_visible()
                expect(page.locator("#appMode")).to_have_text("Synthetic demo")
                expect(page.locator("#overviewCoverage")).to_contain_text(
                    "Recordings ready to replay"
                )
                page.get_by_role("link", name="Manage recordings & feeds").click()
                expect(page.locator("#recordingInventory")).to_contain_text("demo01")
                page.get_by_role("link", name="Experiment", exact=True).click()
                page.get_by_label("Fixture winner alternate", exact=False).check()
                expect(page.locator("#paperPreview")).to_contain_text(
                    "Sample ask $0.58"
                )
                page.get_by_role(
                    "button", name="Compare experiments", exact=True
                ).click()
                expect(page.get_by_label("Test starts")).to_have_value("2026-01-01")
                expect(page.get_by_label("Test ends before")).to_have_value(
                    "2026-01-03"
                )
                page.get_by_label("Test ends before").fill("2026-01-02")
                preview = page.get_by_role("button", name="Preview combinations")
                preview.click()
                expect(page.locator("#experimentPreview")).to_contain_text(
                    "4 combinations"
                )
                start = page.get_by_role("button", name="Start experiment")
                page.locator("#experimentFee").fill("0.02")
                expect(start).to_be_disabled()
                page.locator("#experimentFee").fill("0.01")
                preview.click()
                expect(start).to_be_enabled()
                start.click()
                page.get_by_role("button", name="Cancel experiment").click()
                expect(page.locator("#experimentPreview")).to_have_text(
                    "Experiment cancelled."
                )
                start.click()
                expect(page.locator("#experimentPreview")).to_have_text(
                    "Experiment complete.", timeout=15000
                )
                fill = (
                    page.locator("#experimentResults summary")
                    .filter(has_text="fixed edge")
                    .first
                )
                fill.click()
                page.get_by_role("button", name="Exact book").first.click()
                expect(page.locator("#experimentProof")).to_contain_text(
                    "DEMO-FOOTBALL-HOME"
                )
                page.get_by_role("button", name="Exact field state").first.click()
                expect(page.locator("#experimentProof")).to_contain_text("game_state")
                assert inspect(tmp_path, spec)["run_count"] == 4
                page.goto(
                    f"http://127.0.0.1:{server.server_port}/#paper?model={PAPER_MODEL}&name=Recorded+model&task=margin"
                )
                expect(page.locator("#paperEligibility")).to_contain_text(
                    "matching recording and model"
                )
                expect(
                    page.get_by_label("Fixture winner", exact=False).first
                ).to_be_checked()
                page.goto(
                    f"http://127.0.0.1:{server.server_port}/#paper?model=absent&name=Unrecorded+model&task=margin"
                )
                expect(page.locator("#paperEligibility")).to_contain_text(
                    "No recording contains forecasts from this exact model"
                )
                expect(
                    page.get_by_role("button", name="Start simulation")
                ).to_be_disabled()
        finally:
            server.shutdown()
            worker.join()
