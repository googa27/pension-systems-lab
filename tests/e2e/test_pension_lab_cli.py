from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PENSION_LAB = ROOT / ".venv" / "bin" / "pension-lab"
PENSION_LAB_COMMAND = PENSION_LAB.as_posix() if PENSION_LAB.exists() else "pension-lab"


def _run_pension_lab(command: str) -> dict[str, Any]:
    completed = subprocess.run(
        [PENSION_LAB_COMMAND, command],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def test_console_script_capabilities_and_demo() -> None:
    capabilities = _run_pension_lab("capabilities")
    assert capabilities["cli"] == "pension-lab"
    assert "demo" in capabilities["commands"]

    demo = _run_pension_lab("demo")
    assert demo["scenario"] == "small_two_sex_transport_smoke"
    assert demo["nonnegative"] is True


def test_console_script_pension_demo_credits_the_full_contribution() -> None:
    payload = _run_pension_lab("pension-demo")
    assert payload["status"] == "ok"
    assert payload["research_only"] is True
    assert payload["policy"]["official"] is False
    assert payload["contribution"]["account_contribution"] == "100.00"
    assert payload["worker_charge"] == "112.00"
    assert payload["account_balance"] == "100.00"
    # 100.00 / (1 + 0.96 / 1.02 + 0.91 / 1.02**2)
    assert payload["annual_pension"] == "35.51"
