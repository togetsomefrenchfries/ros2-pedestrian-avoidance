"""Exercise arena process cleanup without running ROS or Gazebo."""
from pathlib import Path
import subprocess
import sys
import unittest


class EnvironmentProcessTests(unittest.TestCase):
    def test_orphaned_launch_child_is_stopped_before_supervisor_returns(self):
        result = subprocess.run(
            [sys.executable, '-m', 'simulation.environment_process',
             'bash', '-c', 'trap "" TERM; sleep 15 & echo $!'],
            check=True, capture_output=True, text=True, timeout=8,
        )
        pid = int(result.stdout.strip())
        stat = Path(f'/proc/{pid}/stat')
        if stat.exists():
            # Some WSL init configurations reap exited orphan processes later.
            state = stat.read_text().rsplit(')', 1)[1].split()[0]
            self.assertEqual(state, 'Z')
