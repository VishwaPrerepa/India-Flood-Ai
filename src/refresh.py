"""
Update this week's forecast (step 8) in the background, so the app can do it
with one click. You don't run this file directly.

The update runs as a separate program, so the map stays usable while it
works. Its progress is written to outputs/refresh.log.
"""

import os
import subprocess
import sys
import threading
import time

import config

LOG = config.OUTPUTS / "refresh.log"
_job = {"process": None, "started": None}
_lock = threading.Lock()


def _command() -> list[str]:
    if getattr(sys, "frozen", False):  # inside the Windows or Linux app
        return [sys.executable, "--refresh"]
    return [sys.executable, str(config.CODE_ROOT / "src" / "08_predict.py")]


def running() -> bool:
    process = _job["process"]
    return process is not None and process.poll() is None


def start() -> bool:
    """Start updating the forecast. Returns False if an update is already running."""
    with _lock:
        if running():
            return False
        log = open(LOG, "w", encoding="utf-8")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        _job["process"] = subprocess.Popen(
            _command(), stdout=log, stderr=subprocess.STDOUT, env=env,
            cwd=str(config.CODE_ROOT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # no black window on Windows
        _job["started"] = time.time()
        return True


def status() -> dict:
    """running, finished (True/False), success, when it started, last log lines."""
    process = _job["process"]
    code = None if process is None else process.poll()
    return {"running": running(), "finished": process is not None and code is not None,
            "success": code == 0, "started": _job["started"], "log": tail()}


def tail(lines: int = 4) -> str:
    try:
        text = LOG.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.strip().splitlines()[-lines:])


def quit_soon(delay: float = 1.5):
    """Close the whole desktop app (used by its Quit button)."""
    def goodbye():
        time.sleep(delay)  # let the browser show "Closing..." first
        if running():
            _job["process"].terminate()
        os._exit(0)
    threading.Thread(target=goodbye, daemon=True).start()
