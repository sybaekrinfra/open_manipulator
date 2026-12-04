"""Stop only a subprocess (or session) created by this application."""

import os
import signal
import subprocess


def stop_process(process, timeout=5., own_group=True):
    """Gracefully stop, then reap; kill any surviving owned group members.

    ``own_group`` requires Popen(start_new_session=True). Launchers may exit
    before their children, so group cleanup also runs for an exited launcher.
    """
    if process is None:
        return

    def send(signum):
        try:
            if own_group:
                os.killpg(process.pid, signum)
            elif process.poll() is None:
                process.send_signal(signum)
        except ProcessLookupError:
            pass

    send(signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL)
        process.wait()
    if own_group:
        # A bash/ros2 launcher can finish while its application is still alive.
        send(signal.SIGKILL)
