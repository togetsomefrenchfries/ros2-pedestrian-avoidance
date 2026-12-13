"""Own one arena's ROS launch and Gazebo children until all have closed."""
import os
import signal
import subprocess
import sys
import time


def signal_group(group, signum):
    try:
        os.killpg(group, signum)
    except ProcessLookupError:
        return False
    return True


def stop_group(group):
    # ROS launch can exit after stopping the Ruby launcher while the actual
    # Gazebo server or GUI is still in its process group.
    for signum, grace in ((signal.SIGTERM, 1.5), (signal.SIGKILL, 0.5)):
        if not signal_group(group, signum):
            return
        until = time.monotonic() + grace
        while time.monotonic() < until:
            if not signal_group(group, 0):
                return
            time.sleep(0.05)


def run_environment(command):
    interrupted = None

    def remember_signal(signum, _frame):
        nonlocal interrupted
        interrupted = signum

    old_int = signal.signal(signal.SIGINT, remember_signal)
    old_term = signal.signal(signal.SIGTERM, remember_signal)
    try:
        with subprocess.Popen(command, start_new_session=True) as launch:
            try:
                while launch.poll() is None and interrupted is None:
                    time.sleep(0.1)
                if interrupted is not None and launch.poll() is None:
                    signal_group(launch.pid, interrupted)
                    try:
                        launch.wait(timeout=8.)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                stop_group(launch.pid)
            status = launch.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    if interrupted is not None:
        return 128 + interrupted
    return status if status >= 0 else 128 - status


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('A launch command is required.')
    raise SystemExit(run_environment(sys.argv[1:]))
