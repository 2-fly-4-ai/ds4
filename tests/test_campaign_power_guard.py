"""Power interruption policy and owned-process cleanup, without a model/GPU."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import campaign_run as runner


class PowerGuard(unittest.TestCase):
    safety = dict(swap_growth_limit_mib=1024, nonfile_memory_limit_gib=112,
                  pressure_consecutive_polls=3, poll_seconds=.01,
                  cleanup_reserve_seconds=2, require_ac_power=True,
                  minimum_battery_percent=20, monitor_gap_limit_seconds=30)

    def reason(self, **change):
        values = dict(safety=self.safety, current=dict(swap_mib=0),
                      initial=dict(swap_mib=0), power=dict(ac=True, charge_percent=50),
                      gap=2, pressure=0, now=10, deadline=20)
        values.update(change)
        return runner.interruption_reason(**values)

    def test_normal(self):
        self.assertIsNone(self.reason())

    def test_loss_of_ac(self):
        self.assertEqual(self.reason(power=dict(ac=False, charge_percent=99)), "AC power disconnected")

    def test_reserve(self):
        self.assertEqual(self.reason(power=dict(ac=True, charge_percent=19)), "battery below reserve")

    def test_sleep_takes_precedence(self):
        self.assertEqual(self.reason(gap=6109, now=10000, current=dict(swap_mib=11000)), "monitoring gap")

    def test_original_memory_and_deadline_limits(self):
        self.assertEqual(self.reason(current=dict(swap_mib=1025)), "swap growth")
        self.assertEqual(self.reason(pressure=3), "sustained memory pressure")
        self.assertEqual(self.reason(now=20), "deadline")

    def test_power_parse_fails_closed(self):
        with patch.object(runner.subprocess, "check_output", return_value="unavailable"):
            with self.assertRaises(RuntimeError):
                runner.power_state()
        with patch.object(runner.subprocess, "check_output", return_value="Now drawing from 'AC Power'\n -InternalBattery-0 23%; charging"):
            self.assertEqual(runner.power_state(), dict(ac=True, charge_percent=23))

    def test_actual_owned_process_stops_and_latches(self):
        with tempfile.TemporaryDirectory(prefix="ds4-power-guard-") as name:
            root = Path(name)
            config = dict(safety=self.safety, main_root=name, baseline_commit="test",
                          deadline_unix=time.time()+60, job_seconds={"power-loss": 3600})
            args = argparse.Namespace(seconds=30, job="power-loss", non_model=False)
            command = [sys.executable, "-c", "import time; time.sleep(30)"]
            with patch.object(runner, "active_workers", return_value=[]), \
                 patch.object(runner, "memory", return_value=dict(swap_mib=0, nonfile_gib=1)), \
                 patch.object(runner, "power_state", side_effect=[dict(ac=True, charge_percent=50), dict(ac=False, charge_percent=50)]), \
                 patch.object(runner.subprocess, "check_output", return_value="test"), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.run_locked(root, config, args, command), 1)
            status = json.loads((root/"jobs/power-loss/status.json").read_text())
            self.assertIsNotNone(status["exit_code"])
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["job_seconds"], 3600)
            self.assertEqual(status["requested_seconds"], 30)
            self.assertEqual(status["deadline_unix"], config["deadline_unix"]-2)
            self.assertEqual(json.loads((root/"SAFETY_STOP.json").read_text())["reason"], "AC power disconnected")


if __name__ == "__main__":
    unittest.main()
