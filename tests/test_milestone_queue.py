"""Check the project gate against independent completed and active plans."""

import runpy
from pathlib import Path

import pytest

GATE = Path(__file__).parents[1] / ".agents/skills/next-milestone/scripts/milestone.py"


def _plan(number, done=False):
    return f"""Milestone count = 1
## Phase 1 — Example
- [{"x" if done else " "}] M{number:02} Deliver a measurement
**Spec** Example
**Goal** Example
**Build** Example
**Verify**
- `test_first` First
- `test_second` Second
- `test_third` Third
"""


def test_active_queue_respects_archived_test_identity(tmp_path, capsys):
    gate = runpy.run_path(str(GATE))
    previous = tmp_path / gate["ARCHIVE"]
    active = tmp_path / gate["PLAN"]
    previous.parent.mkdir(parents=True)
    previous.write_text(_plan(1, True), encoding="utf8")
    active.write_text(_plan(0), encoding="utf8")
    execute = gate["execute"]
    with pytest.raises(ValueError, match="Missing checked tests"):
        execute(tmp_path, "next")
    old_test = tmp_path / "tests/acceptance/test_m01.py"
    old_test.parent.mkdir(parents=True)
    old_test.touch()
    execute(tmp_path, "next")
    prompt = capsys.readouterr().out
    assert "tests/acceptance/test_live_m00.py" in prompt
    with pytest.raises(ValueError, match="Missing tests/acceptance/test_live_m00.py"):
        execute(tmp_path, "verify", "M00")
    with pytest.raises(ValueError, match="first unchecked"):
        execute(tmp_path, "finish", "M02")
    assert active.read_text(encoding="utf8") == _plan(0)
    assert previous.read_text(encoding="utf8") == _plan(1, True)
    for bad in (1, 2):
        active.write_text(_plan(bad), encoding="utf8")
        with pytest.raises(ValueError, match="Unexpected goal"):
            execute(tmp_path, "next")
    active.write_text(_plan(0), encoding="utf8")
    previous.write_text(_plan(1), encoding="utf8")
    with pytest.raises(ValueError, match="unfinished"):
        execute(tmp_path, "check")
