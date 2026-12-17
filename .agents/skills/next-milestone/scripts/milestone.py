"""Select, test and close the first pending goal. Python 3.10+, stdlib only."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PLAN = "docs/PLAN.md"
ARCHIVE = "docs/archive/OG_PLAN.md"
TASK = re.compile(r"^- \[([ x])\] (M\d{2}) (.+)$", re.MULTILINE)
PHASE = re.compile(r"^## Phase \d+ .+$", re.MULTILINE)
TEST = re.compile(r"^- `(test_[a-z0-9_]+)` ", re.MULTILINE)


@dataclass(frozen=True)
class Goal:
    key: str
    done: bool
    mark: int
    phase: str
    text: str
    tests: tuple[str, ...]
    test_prefix: str = ""

    @property
    def file(self):
        return f"tests/acceptance/test_{self.test_prefix}{self.key.lower()}.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse(text, *, test_prefix="", first=1):
    count = re.search(r"^Milestone count = (\d+)$", text, re.MULTILINE)
    matches = list(TASK.finditer(text))
    phases = list(PHASE.finditer(text))
    require(count and matches and len(matches) == int(count[1]), "Goal count mismatch")
    require(
        len(re.findall(r"^- \[", text, re.MULTILINE)) == len(matches),
        "Invalid checkbox",
    )
    require(phases and phases[0].start() < matches[0].start(), "Missing phase")
    goals = []
    pending = False
    for i, m in enumerate(matches):
        key = m[2]
        done = m[1] == "x"
        require(key == f"M{i + first:02d}", f"Unexpected goal {key} at row {i + 1}")
        require(not (pending and done), f"{key} checked out of order")
        pending = pending or not done
        phase = [p for p in phases if p.start() < m.start()][-1]
        end = min(
            [p.start() for p in phases if p.start() > m.start()]
            + [matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        )
        block = text[m.start() : end].strip()
        tests = tuple(TEST.findall(block))
        require(
            len(tests) >= 3 and len(set(tests)) == len(tests), f"{key} test contract"
        )
        for tag in ("**Goal**", "**Build**", "**Verify**", "**Spec**"):
            require(tag in block, f"{key} missing {tag}")
        goals.append(Goal(key, done, m.start(1), phase[0], block, tests, test_prefix))
    return goals


def check_report(report, goals):
    cases = ET.parse(report).findall(".//testcase")
    require(cases, "No tests collected")
    for case in cases:
        require(
            not any(case.find(t) is not None for t in ("skipped", "failure", "error")),
            f"Non-pass: {case.get('name')}",
        )
    for g in goals:
        module = g.file.removesuffix(".py").replace("/", ".")
        for name in g.tests:
            found = [
                c
                for c in cases
                if c.get("classname") == module and c.get("name") == name
            ]
            require(len(found) == 1, f"Expected exactly one {g.file}::{name}")
    return len(cases)


def inputs(root):
    # Fingerprint project-controlled source only. Ignore generated outputs and raw data.
    files = [root / f for f in ("pyproject.toml", "uv.lock", ".python-version")]
    for d in ("src", "tests", "configs", "fixtures", "scripts", "infra", "web/src"):
        files.extend(
            p
            for p in (root / d).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def run_checks(root, goals):
    for g in goals:
        require((root / g.file).is_file(), f"Missing {g.file}")
    before = inputs(root)
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "suite.xml"
        commands = [
            ["ruff", "format", "--check", "src", "tests"],
            ["ruff", "check", "src", "tests"],
            [
                "python",
                "-m",
                "pytest",
                "tests",
                "-q",
                "--strict-markers",
                "--runxfail",
                "-o",
                "junit_family=xunit2",
                "--junitxml",
                str(report),
            ],
        ]
        for command in commands[:2]:
            for folder in ("scripts", "fixtures"):
                if (root / folder).is_dir():
                    command.append(folder)
        if any(g.key == "M09" for g in goals):
            commands.append(
                [
                    "--extra",
                    "gpu",
                    "python",
                    "scripts/check_accelerator.py",
                    "--device",
                    "auto",
                ]
            )
        for args in commands:
            cmd = ["uv", "run", "--locked", *args]
            print(">", *cmd, flush=True)
            env = dict(
                os.environ,
                PYTEST_ADDOPTS="",
                SATLAB_HOME=str(Path(tmp) / "lab"),
                SATLAB_OFFLINE="1",
                PYTHONHASHSEED="0",
            )
            # A Windows interpreter shim can leak its own standard library to uv.
            env.pop("PYTHONHOME", None)
            env.pop("PYTHONPATH", None)
            if args[0] == "--extra":
                env["UV_PROJECT_ENVIRONMENT"] = str(root / ".venv-gpu")
            subprocess.run(cmd, cwd=root, check=True, env=env)
        passed = check_report(report, goals)
    require(inputs(root) == before, "Inputs changed during verification. Retry.")
    return {"passed": passed, "source_sha256": before}


def write_atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def execute(root, action, key=None):
    archived = root / ARCHIVE
    original = archived.read_bytes()
    completed = parse(original.decode("utf-8").replace("\r\n", "\n"))
    require(all(g.done for g in completed), "Archive contains an unfinished goal")
    path = root / PLAN
    raw = path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    goals = parse(text, test_prefix="live_", first=0)
    for goal in completed + goals:
        if goal.done:
            require((root / goal.file).is_file(), f"Missing checked tests: {goal.file}")
    pending = next((g for g in goals if not g.done), None)
    if action == "check":
        print(
            f"{len(goals)} milestones, {sum(g.done for g in goals)} checked. "
            f"Next: {pending.key if pending else 'complete'}"
        )
        return
    if action == "next":
        if not pending:
            print("All milestones checked. Stop.")
            return
        print(
            text[: PHASE.search(text).start()].strip(),
            pending.phase,
            pending.text,
            f"Test file: {pending.file}",
            sep="\n\n",
        )
        return
    if action == "audit":
        scope = completed + [g for g in goals if g.done]
        print("PASS", run_checks(root, scope))
        return
    require(pending and key == pending.key, "Target must be the first unchecked goal")
    scope = completed + goals[: goals.index(pending) + 1]
    report = run_checks(root, scope)
    if action == "verify":
        print("PASS", key, report)
        return
    require(action == "finish", "Invalid operation")
    require(path.read_bytes() == raw, "Plan changed. Reselect.")
    require(archived.read_bytes() == original, "Archive changed. Reselect.")
    updated = text[: pending.mark] + "x" + text[pending.mark + 1 :]
    if b"\r\n" in raw:
        updated = updated.replace("\n", "\r\n")
    write_atomic(path, updated.encode())
    print(f"Verified and checked {key}. {report['passed']} tests passed.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["check", "next", "verify", "finish", "audit"]
    )
    parser.add_argument("id", nargs="?")
    args = parser.parse_args()
    try:
        execute(ROOT, args.action, args.id)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ET.ParseError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"BLOCKED: {exc}")
