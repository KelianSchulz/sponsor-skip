#!/usr/bin/env bash
# Installs the Sponsor Skip Safari companion for the current user only.
#
# What it does (no sudo, nothing system-wide):
#   1. copies every file listed in safari/MANIFEST into
#      ~/Library/Application Support/sponsor-skip-safari/app/
#   2. creates a private Python venv there (stdlib only, nothing pip-installed)
#   3. runs the companion's self-check
#   4. writes a LaunchAgent so the companion starts at login, and (re)starts it
#
# Works from a repo checkout and from the release ZIP, because both use the
# same repo-relative layout: the sources are always at "$(dirname "$0")/..".
#
# Environment overrides (mostly for tests):
#   SPONSOR_SKIP_PYTHON             Python interpreter used to create the venv
#   SPONSOR_SKIP_LAUNCHCTL          launchctl binary (tests pass a fake script)
#   SPONSOR_SKIP_ALLOW_NON_DARWIN=1 allow running on non-macOS (tests only)
#   SPONSOR_SKIP_SELFCHECK_CMD      TEST-ONLY: shell command run instead of the
#                                   real self-check. Never set this for real installs.

# -e: stop on the first failing command, -u: unset variables are errors,
# -o pipefail: a pipeline fails if any part of it fails.
set -euo pipefail

# Python must not write .pyc caches anywhere during installation: Apple's
# /usr/bin/python3 would put them into ~/Library/Caches/com.apple.python/,
# outside our folders, where uninstall.sh could not clean them up.
export PYTHONDONTWRITEBYTECODE=1

LABEL="io.github.kelianschulz.sponsor-skip.safari"
INSTALL_DIR="$HOME/Library/Application Support/sponsor-skip-safari"
APP_DIR="$INSTALL_DIR/app"
VENV_DIR="$INSTALL_DIR/venv"
VENV_PYTHON="$VENV_DIR/bin/python"
LOG_DIR="$HOME/Library/Logs/sponsor-skip"
PLIST_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$PLIST_DIR/$LABEL.plist"
LAUNCHCTL="${SPONSOR_SKIP_LAUNCHCTL:-launchctl}"

# "cd ... && pwd" turns the possibly relative script location into an absolute path.
SOURCE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST_PATH="$SOURCE_ROOT/safari/MANIFEST"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

# --- 1. Platform check -------------------------------------------------------
# launchd, osascript and Safari only exist on macOS.
if [ "$(uname)" != "Darwin" ] && [ "${SPONSOR_SKIP_ALLOW_NON_DARWIN:-}" != "1" ]; then
    fail "This installer only works on macOS."
fi

# --- 2. Find a Python >= 3.9 -------------------------------------------------
# Prefer Apple's /usr/bin/python3: unlike Homebrew's Python it does not disappear
# on "brew upgrade", which would break the venv and re-trigger the macOS
# Automation prompt. Without the Command Line Tools /usr/bin/python3 is only a
# stub that opens an install dialog, so we check "xcode-select -p" first.
if [ -n "${SPONSOR_SKIP_PYTHON:-}" ]; then
    PYTHON_BIN="$SPONSOR_SKIP_PYTHON"
elif [ -x /usr/bin/python3 ] && /usr/bin/xcode-select -p >/dev/null 2>&1 \
    && /usr/bin/python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
    PYTHON_BIN="/usr/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    PYTHON_BIN="/usr/bin/python3"
fi

# Let Python judge its own version: simpler and more reliable than parsing "--version".
python_is_new_enough() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1
}

if ! python_is_new_enough "$PYTHON_BIN"; then
    fail "Python 3.9 or newer is required (tried: $PYTHON_BIN). Install it, or set SPONSOR_SKIP_PYTHON."
fi

# --- 3. Read MANIFEST and make sure every file exists --------------------------
[ -f "$MANIFEST_PATH" ] || fail "MANIFEST not found: $MANIFEST_PATH"

MANIFEST_FILES=()
# "|| [ -n "$line" ]" also handles a last line without a trailing newline.
while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"                                   # drop "# comment" part
    line="$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    [ -z "$line" ] && continue
    # Refuse paths that could escape the app folder.
    case "$line" in
        /* | *..*) fail "Invalid path in MANIFEST: $line" ;;
    esac
    MANIFEST_FILES+=("$line")
done < "$MANIFEST_PATH"

[ "${#MANIFEST_FILES[@]}" -gt 0 ] || fail "MANIFEST lists no files."

missing_count=0
for relative_path in "${MANIFEST_FILES[@]}"; do
    if [ ! -f "$SOURCE_ROOT/$relative_path" ]; then
        echo "ERROR: file listed in MANIFEST is missing: $relative_path" >&2
        missing_count=$((missing_count + 1))
    fi
done
[ "$missing_count" -eq 0 ] || fail "$missing_count MANIFEST file(s) missing in $SOURCE_ROOT"

# --- 4. Copy the payload into a staging folder ---------------------------------
# We stage into app.new and only swap it in after the self-check passed, so a
# broken upgrade leaves the previous working install untouched. A fresh folder
# also means files removed from MANIFEST do not linger after an upgrade.
mkdir -p "$INSTALL_DIR"
STAGING_DIR="$INSTALL_DIR/app.new"
rm -rf "$STAGING_DIR"
mkdir -p "$STAGING_DIR"

# Clean up the staging folder if we exit early (EXIT trap runs on any exit).
trap 'rm -rf "$STAGING_DIR"' EXIT

for relative_path in "${MANIFEST_FILES[@]}"; do
    mkdir -p "$(dirname "$STAGING_DIR/$relative_path")"
    # -p keeps permissions, so install.sh/uninstall.sh stay executable.
    cp -p "$SOURCE_ROOT/$relative_path" "$STAGING_DIR/$relative_path"
done

# --- 5. Private venv (stdlib only) -------------------------------------------
# --without-pip: we install no packages, so pip would only waste time and space.
# Recreate the venv if its python is gone or broken (e.g. Homebrew upgraded the base Python).
if [ -x "$VENV_PYTHON" ] && python_is_new_enough "$VENV_PYTHON"; then
    echo "Using existing venv: $VENV_DIR"
else
    echo "Creating venv: $VENV_DIR"
    rm -rf "$VENV_DIR"
    "$PYTHON_BIN" -m venv --without-pip "$VENV_DIR"
fi

# --- 6. Self-check -----------------------------------------------------------
# Runs against the staged files; --no-safari avoids touching Safari during install.
echo "Running self-check..."
if [ -n "${SPONSOR_SKIP_SELFCHECK_CMD:-}" ]; then
    # TEST-ONLY hook, see header.
    selfcheck_status=0
    bash -c "$SPONSOR_SKIP_SELFCHECK_CMD" || selfcheck_status=$?
else
    selfcheck_status=0
    PYTHONDONTWRITEBYTECODE=1 "$VENV_PYTHON" "$STAGING_DIR/safari/sponsor_skip_safari.py" \
        --check --no-safari || selfcheck_status=$?
fi
if [ "$selfcheck_status" -ne 0 ]; then
    fail "Self-check failed (exit code $selfcheck_status). LaunchAgent was NOT installed."
fi

# Stop a running old version before swapping files, so it never runs a mix of
# old and new files. "gui/<uid>" is the launchd domain of the logged-in user's
# GUI session; agents there may send AppleEvents to Safari. Failing here just
# means the agent was not loaded.
DOMAIN="gui/$(id -u)"
"$LAUNCHCTL" bootout "$DOMAIN/$LABEL" >/dev/null 2>&1 || true

# Swap the new payload in.
rm -rf "$APP_DIR"
mv "$STAGING_DIR" "$APP_DIR"
trap - EXIT

# --- 7. Logs folder ------------------------------------------------------------
mkdir -p "$LOG_DIR"

# --- 8. LaunchAgent plist ------------------------------------------------------
# plistlib writes correctly escaped XML; a heredoc would break on paths with "&" or "<".
# The values are passed as argv so no shell quoting ends up inside Python code.
mkdir -p "$PLIST_DIR"
PLIST_TMP="$PLIST_PATH.tmp"
"$VENV_PYTHON" - "$PLIST_TMP" "$LABEL" "$VENV_PYTHON" "$APP_DIR/safari/sponsor_skip_safari.py" \
    "$INSTALL_DIR" "$LOG_DIR" <<'PYTHON'
import plistlib
import sys

plist_path, label, venv_python, companion_script, install_dir, log_dir = sys.argv[1:7]
launchd_log = log_dir + "/launchd.log"
plist = {
    "Label": label,
    "ProgramArguments": [
        venv_python,
        companion_script,
        "--daemon",
        "--data-dir",
        install_dir,
        "--log-dir",
        log_dir,
    ],
    "RunAtLoad": True,
    # Restart after a crash, but not after a clean exit (exit code 0).
    "KeepAlive": {"SuccessfulExit": False},
    # Wait at least 10 s between restarts so a crash loop does not spin the CPU.
    "ThrottleInterval": 10,
    "StandardOutPath": launchd_log,
    "StandardErrorPath": launchd_log,
    "WorkingDirectory": install_dir,
    "EnvironmentVariables": {
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    },
}
with open(plist_path, "wb") as plist_file:
    plistlib.dump(plist, plist_file)
PYTHON

if command -v plutil >/dev/null 2>&1; then
    plutil -lint "$PLIST_TMP" >/dev/null || fail "Generated plist is invalid: $PLIST_TMP"
fi
mv "$PLIST_TMP" "$PLIST_PATH"

# --- 9. (Re)load the agent -----------------------------------------------------
# (The old instance was already stopped above, before the files were swapped.)

# Right after bootout, launchd sometimes still tears the old job down and
# bootstrap fails with "Input/output error". A short retry covers that.
bootstrap_ok=0
for attempt in 1 2 3; do
    if "$LAUNCHCTL" bootstrap "$DOMAIN" "$PLIST_PATH"; then
        bootstrap_ok=1
        break
    fi
    echo "launchctl bootstrap failed (attempt $attempt of 3)." >&2
    if [ "$attempt" -lt 3 ]; then
        sleep 1
    fi
done
[ "$bootstrap_ok" -eq 1 ] || fail "Could not start the LaunchAgent. Check: $LOG_DIR/launchd.log"

# --- 10. Summary ---------------------------------------------------------------
cat <<EOF

Sponsor Skip for Safari is installed and running.
  Installed to: $INSTALL_DIR
  LaunchAgent:  $PLIST_PATH
  Logs:         $LOG_DIR/safari.log (and launchd.log)

One-time setup in Safari / Einmalige Einrichtung in Safari:
  Safari > Settings > Advanced > "Show features for web developers", then
  Develop > "Allow JavaScript from Apple Events".
  (Deutsch: Entwickler > "JavaScript von Apple-Events erlauben")

macOS may ask whether Sponsor Skip / python may control Safari.
Click "Allow" (Deutsch: "Erlauben"), otherwise skipping cannot work.

Uninstall / Deinstallieren:
  "$APP_DIR/safari/uninstall.sh"
EOF
