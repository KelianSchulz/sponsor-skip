#!/usr/bin/env bash
# Builds dist/sponsor-skip-safari-<VERSION>.zip for a GitHub release.
#
# The ZIP contains one top folder, sponsor-skip-safari-<VERSION>/, with every
# MANIFEST file at its repo-relative path (so install.sh works unchanged from
# the unpacked folder), plus LICENSE and README-SAFARI.txt.
#
# Environment overrides (tests):
#   SPONSOR_SKIP_DIST_DIR  output folder instead of <repo>/dist

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST_PATH="$REPO_ROOT/safari/MANIFEST"
VERSION_PATH="$REPO_ROOT/safari/VERSION"
DIST_DIR="${SPONSOR_SKIP_DIST_DIR:-$REPO_ROOT/dist}"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

command -v zip >/dev/null 2>&1 || fail "'zip' command not found."
[ -f "$VERSION_PATH" ] || fail "VERSION not found: $VERSION_PATH"
[ -f "$MANIFEST_PATH" ] || fail "MANIFEST not found: $MANIFEST_PATH"
[ -f "$REPO_ROOT/LICENSE" ] || fail "LICENSE not found: $REPO_ROOT/LICENSE"

# "tr -d" strips the newline and stray spaces from the VERSION file.
VERSION="$(tr -d '[:space:]' < "$VERSION_PATH")"
[ -n "$VERSION" ] || fail "VERSION file is empty."

RELEASE_NAME="sponsor-skip-safari-$VERSION"
mkdir -p "$DIST_DIR"
DIST_DIR="$(cd "$DIST_DIR" && pwd)"
ZIP_PATH="$DIST_DIR/$RELEASE_NAME.zip"

# --- Stage the files in a temp folder ------------------------------------------
# mktemp -d creates a fresh, private temp folder; the EXIT trap deletes it again.
STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE_DIR="$STAGE_ROOT/$RELEASE_NAME"
mkdir -p "$STAGE_DIR"

while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"
    line="$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    [ -z "$line" ] && continue
    case "$line" in
        /* | *..*) fail "Invalid path in MANIFEST: $line" ;;
    esac
    [ -f "$REPO_ROOT/$line" ] || fail "File listed in MANIFEST is missing: $line"
    mkdir -p "$(dirname "$STAGE_DIR/$line")"
    # -p keeps the exec bit on install.sh / uninstall.sh.
    cp -p "$REPO_ROOT/$line" "$STAGE_DIR/$line"
done < "$MANIFEST_PATH"

cp -p "$REPO_ROOT/LICENSE" "$STAGE_DIR/LICENSE"

cat > "$STAGE_DIR/README-SAFARI.txt" <<EOF
Sponsor Skip for Safari (macOS) - version $VERSION
==================================================

This is NOT a Safari extension. It is a small background program (Python
standard library only) that starts at login and adds the "Skip sponsor"
button to YouTube in Safari via Apple Events.

Install (3 steps, in Terminal):
  1. unzip $RELEASE_NAME.zip
  2. cd $RELEASE_NAME
  3. ./safari/install.sh

Needs Python 3.9+ (python3). Installs only for your user, no admin password.
Then in Safari enable once:
  Settings > Advanced > "Show features for web developers", then
  Develop > "Allow JavaScript from Apple Events"
  (Deutsch: Entwickler > "JavaScript von Apple-Events erlauben")
If macOS asks whether python may control Safari, click "Allow" / "Erlauben".

Uninstall:
  ./safari/uninstall.sh
  or: ~/Library/Application\ Support/sponsor-skip-safari/app/safari/uninstall.sh

Security note:
  "Allow JavaScript from Apple Events" (JavaScript von Apple-Events erlauben)
  applies to EVERY app that has Automation permission for Safari, not only to
  Sponsor Skip. Review System Settings > Privacy & Security > Automation, and
  turn the Safari setting off again if you uninstall Sponsor Skip.
EOF

# --- Zip it ------------------------------------------------------------------------
# -r: recurse, -X: no extra file attributes (uid/gid, macOS metadata), -q: quiet.
# Unix permissions (exec bits) are still stored. We zip from STAGE_ROOT so the
# archive starts with the RELEASE_NAME folder.
rm -f "$ZIP_PATH"
(cd "$STAGE_ROOT" && zip -r -X -q "$ZIP_PATH" "$RELEASE_NAME")

# shasum ships with macOS; sha256sum is the Linux equivalent.
if command -v shasum >/dev/null 2>&1; then
    ZIP_SHA256="$(shasum -a 256 "$ZIP_PATH" | cut -d ' ' -f 1)"
else
    ZIP_SHA256="$(sha256sum "$ZIP_PATH" | cut -d ' ' -f 1)"
fi

echo "Built: $ZIP_PATH"
echo "SHA256: $ZIP_SHA256"
