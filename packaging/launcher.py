"""
India Flood AI: the starting point of the Windows and Linux apps.

Double-clicking the app runs this file. It:
  1. copies the starter data (district map, AI models, latest forecast) into
     your user folder the first time, so the app can update them later,
  2. starts the flood map: a small web page that only this computer can see,
  3. opens it in your web browser,
  4. closes itself about a minute after you close the browser tab (or when
     you press "Quit India Flood AI" in the map's side panel).

Special modes (used by the app itself and by the automatic build checks):
  --refresh    update this week's forecast, then exit
  --self-test  check that everything in the app works, without opening
               anything, then exit (0 = all good)

You can also run it from the project folder:  python packaging/launcher.py
"""

import json
import os
import shutil
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)  # True inside the built Windows/Linux app
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
IDLE_SECONDS = 90  # close this long after the last browser tab was closed
STARTER_DATA = ["data/processed", "data/manual", "models", "outputs"]


def home_folder() -> Path:
    """Where the app keeps its data (a folder it's allowed to write to)."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "IndiaFloodAI"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "IndiaFloodAI"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "india-flood-ai"


def log(home: Path, message: str):
    """The app has no text window, so it notes what happens in launcher.log."""
    with open(home / "launcher.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")


def install_starter_data(home: Path, version: str):
    """Copy the data that ships with the app into the user folder: the first
    time, and again after an update (so new models arrive with new data)."""
    marker = home / "app_version.txt"
    if marker.exists() and marker.read_text().strip() == version:
        return
    for part in STARTER_DATA:
        source = BUNDLE / part
        if source.exists():
            shutil.copytree(source, home / part, dirs_exist_ok=True)
    marker.write_text(version)
    log(home, f"installed starter data for version {version}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
            return r.read().strip() == b"ok"
    except OSError:
        return False


def already_running(home: Path) -> bool:
    """If the app is already open, just show it again instead of starting twice."""
    try:
        port = json.loads((home / "running.json").read_text())["port"]
    except (OSError, ValueError, KeyError):
        return False
    if healthy(port):
        webbrowser.open(f"http://localhost:{port}")
        return True
    return False


def open_browser_when_ready(home: Path, port: int):
    for _ in range(480):  # wait up to 4 minutes (the first start can be slow)
        if healthy(port):
            webbrowser.open(f"http://localhost:{port}")
            log(home, f"opened the map at http://localhost:{port}")
            return
        time.sleep(0.5)
    log(home, "the map didn't start within 4 minutes")


def close_when_idle(home: Path):
    """Quit about a minute after the last browser tab is closed, unless the
    forecast is being updated."""
    seen_a_tab, idle_since = False, None
    while True:
        time.sleep(5)
        try:
            from streamlit.runtime import Runtime
            if not Runtime.exists():
                continue
            tabs = Runtime.instance()._session_mgr.num_active_sessions()
        except Exception:  # Streamlit changed: the Quit button still works
            continue
        updating = getattr(sys.modules.get("refresh"), "running", lambda: False)()
        if tabs > 0 or updating:
            seen_a_tab, idle_since = seen_a_tab or tabs > 0, None
        elif seen_a_tab:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > IDLE_SECONDS:
                log(home, "no browser tab open: closing")
                os._exit(0)


def serve(home: Path, port: int):
    """Start the flood map (Streamlit) on this computer only."""
    os.environ["FLOOD_AI_DESKTOP"] = "1"
    (home / "running.json").write_text(json.dumps({"port": port, "pid": os.getpid()}))
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(BUNDLE / "app.py"),
                "--server.port", str(port), "--server.address", "127.0.0.1",
                "--server.headless", "true", "--global.developmentMode", "false",
                "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none",
                "--client.toolbarMode", "minimal", "--theme.base", "light"]
    sys.exit(cli.main())


def run_refresh(home: Path):
    """Update this week's forecast (step 8). Used by the app's Refresh button."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("predict", BUNDLE / "src" / "08_predict.py")
    step8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step8)
    sys.argv = ["08_predict.py"]
    step8.main()


def self_test(home: Path) -> int:
    """Check every part of the app without opening anything. Returns 0 if all good."""
    report = home / "self-test.log"
    lines = []

    def say(text):
        lines.append(text)
        print(text, flush=True)
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import geopandas as gpd
        import pandas as pd

        import config
        import model
        say(f"India Flood AI {config.VERSION}: data folder {config.ROOT}")
        shapes = gpd.read_file(config.PROCESSED / "districts.geojson")
        say(f"map: {len(shapes)} districts")
        models, info = model.load()
        live = pd.read_parquet(config.OUTPUTS / "live_features.parquet")
        scores = model.predict(models, live[info["features"]])
        assert len(scores) == 731 and ((scores >= 0) & (scores <= 1)).all()
        say(f"AI: {len(models)} models give a score for all {len(scores)} districts")
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(BUNDLE / "app.py"), default_timeout=600).run()
        if app.exception:
            raise RuntimeError(f"the app raised: {[e.value for e in app.exception]}")
        say(f"web app: all {len(app.tabs)} tabs work")
        say("SELF-TEST PASSED")
        return 0
    except Exception:
        say(traceback.format_exc())
        say("SELF-TEST FAILED")
        return 1


def main():
    # Streamlit settings for a packaged app: quiet logs, no usage statistics
    os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
    os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "warning")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    home = home_folder()
    home.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        # A Windows app without a text window has nowhere to print, and any
        # print() would crash it: send that text to a file instead
        stream = open(home / "output.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    os.environ["FLOOD_AI_HOME"] = str(home)          # data, models and outputs go here
    sys.path[:0] = [str(BUNDLE / "src"), str(BUNDLE)]  # the app's own code
    version = (BUNDLE / "VERSION").read_text().strip() if (BUNDLE / "VERSION").exists() else "dev"
    install_starter_data(home, version)

    if "--refresh" in sys.argv:
        run_refresh(home)
        return
    if "--self-test" in sys.argv:
        sys.exit(self_test(home))
    if already_running(home):
        return
    port = free_port()
    log(home, f"starting India Flood AI {version} on port {port}")
    threading.Thread(target=open_browser_when_ready, args=(home, port), daemon=True).start()
    threading.Thread(target=close_when_idle, args=(home,), daemon=True).start()
    serve(home, port)


def _modules_the_app_needs():  # never called: tells the app builder what to include
    import argparse, concurrent.futures, datetime  # noqa: E401, F401
    import folium, geopandas, lightgbm, numpy, pandas, pyarrow, pyogrio, pyproj  # noqa: E401, F401
    import plotly.express, plotly.graph_objects, requests, shapely  # noqa: E401, F401
    import streamlit, streamlit_folium, streamlit.testing.v1, streamlit.web.cli  # noqa: E401, F401


if __name__ == "__main__":
    main()
