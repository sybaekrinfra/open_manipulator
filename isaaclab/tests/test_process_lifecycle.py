"""Exercise real subprocess cleanup without ROS, cameras, or robot motion."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from process_lifecycle import stop_process


class ProcessLifecycleTests(unittest.TestCase):
    def test_launcher_and_nested_application_are_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / 'child.pid'
            child_code = ('import os, signal, time; from pathlib import Path; '
                          'signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                          f'Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(60)')
            # The launcher exits on SIGTERM, while the application ignores it.
            launcher_code = ('import subprocess, sys, time; '
                             f'subprocess.Popen([sys.executable, "-c", {child_code!r}]); time.sleep(60)')
            process = subprocess.Popen([sys.executable, '-c', launcher_code], start_new_session=True)
            self.addCleanup(stop_process, process, .1)
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists())
            child_pid = int(ready.read_text())
            stop_process(process, timeout=.1)
            self.assertIsNotNone(process.returncode)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    state = Path(f'/proc/{child_pid}/stat').read_text().split()[2]
                except FileNotFoundError:
                    break
                if state == 'Z':
                    break  # Exited, awaiting the system's orphan reaper.
                time.sleep(.01)
            else:
                self.fail('Nested application survived owned process group cleanup')

    def test_unresponsive_process_is_killed_and_reaped(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / 'ready'
            code = ('import signal, time; from pathlib import Path; '
                    'signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                    f'Path({str(ready)!r}).touch(); time.sleep(60)')
            process = subprocess.Popen([sys.executable, '-c', code], start_new_session=True)
            self.addCleanup(stop_process, process, .1)
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists())
            stop_process(process, timeout=.05)
            self.assertEqual(process.returncode, -signal.SIGKILL)
