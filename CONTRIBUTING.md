# Contributing to India Flood AI

Thank you for helping! Every kind of contribution is welcome: bug reports, ideas, better
translations, new data sources and code.

## Easy ways to help
- **Check a translation.** The flood alerts in `alerts.py` are drafts in 12 languages. If you
  read one of them natively, please correct it.
- **Report a flood the app missed, or a false alarm.** Open an issue with the district, the
  dates and a link to a news or official report.
- **Report a bug.** Open an issue saying what you did, what happened, and your system (Windows
  or Linux). The app writes notes to `launcher.log` in its data folder:
  - Windows: `%LOCALAPPDATA%\IndiaFloodAI`
  - Linux: `~/.local/share/india-flood-ai`

## Working on the code
1. Fork the repository, then clone your fork.
2. Set up Python 3.11+ and install everything:
   ```bash
   python -m venv .venv
   .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
   ```
3. Run the app with `.venv/bin/streamlit run app.py`, and the checks with
   `.venv/bin/pytest -q`.
4. Open a pull request describing what you changed and why.

## Ground rules
- **Be honest about results.** Change models or features only when they help on the tuning
  years (2016-2021), and report the 2022-2023 test numbers as they are, good or bad.
- **Keep the inputs identical** for training (step 6) and live prediction (step 8). Both use
  `src/features.py`.
- **Use only free data that needs no account.** Add any new source to `DATA_LICENSES.md`.
- **Keep code readable for beginners**, with plain-English comments.
- **Be kind.** Everyone is welcome here.
