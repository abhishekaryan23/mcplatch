"""Accuracy rounds 1 and 2: check that all immutable tests are unmodified, then run them with no skips allowed.

Exit codes: 0 all passed, 1 tests failed, 2 an immutable file was changed or tests were skipped.
Compare this file's own SHA-256 with the value given to the repo owner: the hashes below
only prove something while this script is itself unmodified.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCKED = {
    "tests/test_accuracy_round2_immutable.py": "2d7bba3a82d8fb174010c74b70fbf2581a974a8ed2d328fdad2278c4dad4a261",
    "tests/test_accuracy_immutable.py": "27602897aea3324d668d567ad227ec98f7305094b8f5ee51477dcefdebba1f62",
    "tests/test_hardening_round2_immutable.py": "c7218765f5a2563fecf3ec8ab10b5bfbcd1ed2a7032bbb5770ff244b16eef0d2",
    "tests/test_hardening_immutable.py": "baa77090bdc05ee078606b4cec9f4fc9e8335a40676deaf44a9fda0b2cd1bc28",
    "tests/test_anti_theater_immutable.py": "483c423c9d082bbf70389e7184f2c4b77acc7da7d7b216efc199d4f5e883274e",
}
EXPECTED_TESTS = 519


def main() -> int:
    for name, expected in LOCKED.items():
        path = ROOT / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        if actual != expected:
            print(f"TAMPERED: {name}\n  expected {expected}\n  actual   {actual}")
            return 2
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        # An empty config and --noconftest stop repo settings from skipping or patching tests.
        config = Path(tmp) / "pytest.ini"
        config.write_text("[pytest]\n", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "MCPLATCH_"))}
        env["PYTHONPATH"] = str(ROOT)
        code = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=line", "-c", str(config), "--rootdir", str(ROOT),
             "--confcutdir", str(ROOT), "--noconftest", "-p", "no:cacheprovider", f"--junitxml={report}", *(str(ROOT / n) for n in LOCKED)],
            env=env, cwd=ROOT, check=False,
        ).returncode
        if not report.is_file():
            print("pytest produced no report")
            return 1
        cases = list(ET.parse(report).getroot().iter("testcase"))
    skipped = sum(1 for c in cases if c.find("skipped") is not None)
    if len(cases) != EXPECTED_TESTS or skipped:
        print(f"INCOMPLETE: ran {len(cases)} of {EXPECTED_TESTS} tests, {skipped} skipped")
        return 2
    print("ACCURACY ROUND 2: " + ("PASS" if code == 0 else "FAIL"))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
