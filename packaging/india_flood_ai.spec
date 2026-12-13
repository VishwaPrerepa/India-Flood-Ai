# PyInstaller recipe for the India Flood AI desktop app (Windows and Linux).
#
# It bundles Python, the libraries, the app's code, the AI models and the
# starter data into one folder: dist/IndiaFloodAI/. The Linux AppImage and the
# Windows installer are both made from that folder.
#
# Build (from the project folder):
#     pyinstaller packaging/india_flood_ai.spec --noconfirm
# The GitHub workflow .github/workflows/build-apps.yml does this automatically.

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = Path(SPECPATH).parent  # the project folder

datas, binaries, hiddenimports = [], [], []

# Libraries that need their data files (web pages, map projections, templates)
for package in ["streamlit", "streamlit_folium", "folium", "branca", "altair", "plotly",
                "pyogrio", "pyproj", "shapely", "lightgbm"]:
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h

# Windows: the AI library (LightGBM) needs Microsoft's C++ runtime files, which
# some Windows PCs don't have. Ship them next to LightGBM (Microsoft allows
# apps to include these files, called "app-local deployment").
if sys.platform == "win32":
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll in ["vcomp140.dll", "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]:
        if (system32 / dll).exists():
            binaries.append((str(system32 / dll), "lightgbm/bin"))

# Version information some libraries look up while running
for package in ["streamlit", "pandas", "numpy", "pyarrow", "plotly", "altair", "geopandas",
                "pyogrio", "pyproj", "shapely", "folium", "lightgbm", "requests"]:
    try:
        datas += copy_metadata(package)
    except Exception:
        pass

# The app itself: Streamlit runs app.py from a file, so it goes in as data
datas += [(str(ROOT / "app.py"), "."), (str(ROOT / "alerts.py"), "."),
          (str(ROOT / "VERSION"), "."), (str(ROOT / "packaging" / "icon.png"), ".")]
datas += [(str(path), "src") for path in sorted((ROOT / "src").glob("*.py"))]

# Starter data: copied to the user's folder on first start (see launcher.py)
for name in ["districts.geojson", "districts.csv", "static_features.csv", "upstream_cells.csv"]:
    datas.append((str(ROOT / "data" / "processed" / name), "data/processed"))
datas.append((str(ROOT / "data" / "manual"), "data/manual"))
datas.append((str(ROOT / "models"), "models"))
for path in sorted((ROOT / "outputs").rglob("*")):
    if path.is_file() and path.suffix != ".log":
        datas.append((str(path), str(Path("outputs") / path.relative_to(ROOT / "outputs").parent)))

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    # Used only by the research pipeline, not by the app: leave them out
    excludes=["matplotlib", "sklearn", "rasterio", "tkinter", "IPython", "pytest",
              "PyQt5", "PyQt6", "PySide2", "PySide6", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IndiaFloodAI",
    console=False,  # no black text window on Windows
    icon=str(ROOT / "packaging" / "icon.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="IndiaFloodAI")
