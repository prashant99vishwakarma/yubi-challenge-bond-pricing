"""End-to-end CLI and reproducibility tests."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndCLI(unittest.TestCase):
    def test_cli_run_and_verify_deterministic(self) -> None:
        cmd = [
            sys.executable, "-m", "src.cli", "run",
            "--input", str(PROJECT_ROOT / "data" / "sample_portfolio.json"),
            "--bench-bonds", "1000", "--bench-oracle", "20",
            "--json",
        ]
        out1 = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        out2 = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)

        data1 = json.loads(out1.stdout)
        data2 = json.loads(out2.stdout)
        # Strip wall-clock timing fields before checking exact output determinism
        self.assertEqual(data1["curve_validation"], data2["curve_validation"])
        self.assertEqual(data1["valuations"], data2["valuations"])
        self.assertEqual(data1["auction_clearing"], data2["auction_clearing"])
        self.assertTrue(data1["curve_validation"]["is_valid"])
        self.assertEqual(len(data1["valuations"]), 5)


if __name__ == "__main__":
    unittest.main()
