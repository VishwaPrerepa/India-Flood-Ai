#!/usr/bin/env bash
# Turn the app folder made by PyInstaller (dist/IndiaFloodAI) into one
# double-clickable Linux file: dist/IndiaFloodAI-x86_64.AppImage
#
# Run from anywhere:  bash packaging/linux/build_appimage.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIST="${DIST_DIR:-$ROOT/dist}"     # where PyInstaller put the app (and where the AppImage goes)
BUILD="${BUILD_DIR:-$ROOT/build}"  # scratch space
APPDIR="$BUILD/AppDir"
TOOL="$BUILD/appimagetool-x86_64.AppImage"

[ -d "$DIST/IndiaFloodAI" ] || { echo "Build the app first: pyinstaller packaging/india_flood_ai.spec"; exit 1; }

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/lib"
cp -r "$DIST/IndiaFloodAI" "$APPDIR/usr/lib/IndiaFloodAI"
cp "$ROOT/packaging/linux/india-flood-ai.desktop" "$APPDIR/india-flood-ai.desktop"
cp "$ROOT/packaging/icon.png" "$APPDIR/india-flood-ai.png"
cp "$ROOT/packaging/icon.png" "$APPDIR/.DirIcon"
cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/IndiaFloodAI/IndiaFloodAI" "$@"
APPRUN
chmod +x "$APPDIR/AppRun"

if [ ! -x "$TOOL" ]; then
    mkdir -p "$BUILD"
    curl -fsSL -o "$TOOL" \
        https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
    chmod +x "$TOOL"
fi

# --appimage-extract-and-run: works even on computers without FUSE
ARCH=x86_64 "$TOOL" --appimage-extract-and-run --no-appstream "$APPDIR" \
    "$DIST/IndiaFloodAI-x86_64.AppImage"
echo "Made $DIST/IndiaFloodAI-x86_64.AppImage"
