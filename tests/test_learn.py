import math
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core import zoo
from satlab.domains.cfb import in_game
from satlab.domains.cfb.learn import lessons

WEIGHTS = dict.fromkeys(in_game.FEATURES, 0.0) | {
    "lead_pressure": 0.5,
    "elo_remaining": 1.0,
    "home_field": 0.3,
    "field": 0.4,
}


def _publish_prior(home):
    state = {
        "algorithm": "pre_snap_logistic",
        "columns": in_game.FEATURES,
        "weights": [WEIGHTS[c] for c in in_game.FEATURES],
        "intercept": -0.1,
    }
    run = {
        "id": "batch2_prior_logistic_2025",
        "model": "prior_logistic",
        "task": "in_game",
        "season": 2025,
        "algorithm": state["algorithm"],
        "features": state["columns"],
    }
    zoo.publish(home / "batch2/zoo", {"runs": [run], "summary": []}, {run["id"]: state})


def test_lessons_load_saved_states_and_tolerate_missing_batches(tmp_path):
    assert lessons(tmp_path) == {"batch2": None, "batch3": None, "states": {}}
    _publish_prior(tmp_path)
    result = lessons(tmp_path)
    assert result["batch3"] is None
    assert result["states"]["prior_logistic"]["run"] == "batch2_prior_logistic_2025"
    assert result["states"]["prior_logistic"]["intercept"] == -0.1


def test_learn_tab_demo_uses_saved_coefficients(tmp_path):
    _publish_prior(tmp_path)
    # Demo defaults: home trails by 3 with 8 minutes left, home ball at its own 45,
    # home Elo edge of 3 points, home site.
    remaining = 8 * 60
    x = {
        "lead_pressure": -3 / math.sqrt((remaining + 90) / 60),
        "elo_remaining": 3 / 10 * math.sqrt(remaining / 3600),
        "home_field": 1,
        "field": (50 - 45) / 50,
    }
    expected = 1 / (1 + math.exp(-(-0.1 + sum(WEIGHTS[k] * v for k, v in x.items()))))
    with lab.serve(lab.DemoLab(tmp_path), 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw, pw.chromium.launch() as browser:
                page = browser.new_page()
                page.goto(
                    f"http://127.0.0.1:{server.server_port}/#learn?lesson=presnap"
                )
                bars = page.locator("#learnDemo .learn-bars strong")
                expect(bars.first).to_have_text(f"{100 * expected:.1f}%")
                page.locator("#igPos").select_option("-1")
                expect(bars.first).not_to_have_text(f"{100 * expected:.1f}%")
                page.get_by_role(
                    "button", name="A lead's value grows as time runs out"
                ).click()
                expect(page.locator("#learnFeedback")).to_contain_text("Correct.")
                expect(page.locator("#learnProgress")).to_contain_text("1 of")
                page.get_by_role("link", name="Elo ratings").click()
                expect(page.locator("#learnLesson h2")).to_have_text("Elo ratings")
                # Equal ratings at home: 50 Elo of home field.
                page.locator("#eloA").fill("1600")
                page.locator("#eloA").dispatch_event("input")
                expect(
                    page.locator("#learnDemo .learn-bars strong").first
                ).to_have_text(f"{100 / (1 + 10 ** (-50 / 400)):.1f}%")
        finally:
            server.shutdown()
            worker.join()
