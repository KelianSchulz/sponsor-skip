#!/usr/bin/env bash
# Removes the Sponsor Skip Safari companion installed by install.sh.
#
# Touches only these paths:
#   ~/Library/LaunchAgents/io.github.kelianschulz.sponsor-skip.safari.plist
#   ~/Library/Application Support/sponsor-skip-safari/
#   ~/Library/Logs/sponsor-skip/
# Safe to run when nothing is installed (exits 0).
#
# Environment overrides (tests):
#   SPONSOR_SKIP_LAUNCHCTL  launchctl binary (tests pass a fake script)

set -euo pipefail

LABEL="io.github.kelianschulz.sponsor-skip.safari"
INSTALL_DIR="$HOME/Library/Application Support/sponsor-skip-safari"
LOG_DIR="$HOME/Library/Logs/sponsor-skip"
PLIST_PATH="$HOME/Library/LaunchAgents/$LABEL.plist"
COMPANION_SCRIPT="$INSTALL_DIR/app/safari/sponsor_skip_safari.py"
LAUNCHCTL="${SPONSOR_SKIP_LAUNCHCTL:-launchctl}"

# --- 1. Stop the agent -----------------------------------------------------------
# bootout fails when the agent is not loaded; that is fine here.
if "$LAUNCHCTL" bootout "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
    echo "Stopped LaunchAgent: $LABEL"
else
    echo "LaunchAgent was not running: $LABEL"
fi

# --- 2. Kill stray companion processes ----------------------------------------
# E.g. one started by hand from the install folder. We match the full companion
# script path (not just the install folder) so this script never kills itself
# when it is run from inside the install folder.
# pkill -f treats the pattern as a regex, so escape regex special characters.
escaped_pattern="$(printf '%s' "$COMPANION_SCRIPT" | sed -e 's/[][\.*^$+?(){}|]/\\&/g')"
if command -v pkill >/dev/null 2>&1; then
    # pkill exits 1 when nothing matched; that is not an error for us.
    if pkill -f "$escaped_pattern" 2>/dev/null; then
        echo "Stopped stray companion processes."
    fi
fi

# --- 3. Remove files -------------------------------------------------------------
remove_path() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        rm -rf "$1"
        echo "Removed: $1"
    else
        echo "Not present: $1"
    fi
}

remove_path "$PLIST_PATH"
remove_path "$INSTALL_DIR"
remove_path "$LOG_DIR"
# Log file of the v1.0 companion (tools/safari_companion.py --install-autostart).
remove_path "$HOME/Library/Logs/SponsorSkip-Safari.log"

echo
echo "Sponsor Skip for Safari is uninstalled."
echo "Optional: turn off Safari > Develop > \"Allow JavaScript from Apple Events\""
echo "(Entwickler > \"JavaScript von Apple-Events erlauben\") if no other app needs it."
