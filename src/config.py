"""
Settings shared by all the scripts: mainly where files are saved.

The code lives in CODE_ROOT (this project folder). Data, models and outputs
live in ROOT, which is the same folder unless the environment variable
FLOOD_AI_HOME says otherwise. The desktop app sets it to a folder in your
user profile, because programs usually can't write inside their own install
folder.
"""

import os
from pathlib import Path

# ---- Folders -----------------------------------------------------------------
CODE_ROOT = Path(__file__).resolve().parent.parent
_version_file = CODE_ROOT / "VERSION"
VERSION = _version_file.read_text().strip() if _version_file.exists() else "dev"
ROOT = Path(os.environ.get("FLOOD_AI_HOME", CODE_ROOT))
RAW = ROOT / "data" / "raw"              # downloads, exactly as they arrived
PROCESSED = ROOT / "data" / "processed"  # cleaned tables made by our scripts
MANUAL = ROOT / "data" / "manual"        # hand-made tables (e.g. the 2024-25 flood list)
OUTPUTS = ROOT / "outputs"               # charts, predictions, logs
MODELS = ROOT / "models"                 # the trained AI models
for _folder in (RAW, PROCESSED, OUTPUTS, MODELS):
    _folder.mkdir(parents=True, exist_ok=True)
