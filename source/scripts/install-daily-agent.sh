#!/usr/bin/env bash
# Installs (or removes with --uninstall) a launchd job that runs daily-content-agent.sh every morning.
# Usage: install-daily-agent.sh [--hour 7] [--minute 30] | --uninstall
set -euo pipefail

LABEL="in.ailearnings.daily-content"
PLIST="${HOME}/Library/LaunchAgents/${LABEL}.plist"
DOMAIN="gui/$(id -u)"
HOUR=7
MINUTE=30

while [[ $# -gt 0 ]]; do
  case "$1" in
    --uninstall)
      launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
      rm -f "$PLIST"
      echo "Removed $LABEL"
      exit 0 ;;
    --hour)   HOUR="$2"; shift 2 ;;
    --minute) MINUTE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ "$HOUR" =~ ^([01]?[0-9]|2[0-3])$ ]] || { echo "--hour must be 0-23" >&2; exit 2; }
[[ "$MINUTE" =~ ^[0-5]?[0-9]$ ]] || { echo "--minute must be 0-59" >&2; exit 2; }

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/daily-content-agent.sh"
[[ -x "$SCRIPT" ]] || { echo "$SCRIPT is missing or not executable" >&2; exit 1; }

AGENT_PATH=""
for bin in node claude gh git; do
  p="$(command -v "$bin")" || { echo "$bin not found on PATH" >&2; exit 1; }
  AGENT_PATH="${AGENT_PATH:+$AGENT_PATH:}$(dirname "$p")"
done
AGENT_PATH="$(printf '%s' "$AGENT_PATH:/usr/bin:/bin:/usr/sbin:/sbin" | tr ':' '\n' | awk '!seen[$0]++' | paste -sd: -)"

mkdir -p "$(dirname "$PLIST")" "${HOME}/Library/Logs/ailearnings-agent"
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${SCRIPT}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>${AGENT_PATH}</string>
  </dict>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key><integer>${HOUR}</integer>
    <key>Minute</key><integer>${MINUTE}</integer>
  </dict>
  <key>StandardOutPath</key><string>${HOME}/Library/Logs/ailearnings-agent/launchd.log</string>
  <key>StandardErrorPath</key><string>${HOME}/Library/Logs/ailearnings-agent/launchd.log</string>
</dict>
</plist>
PLIST

plutil -lint "$PLIST" >/dev/null
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Installed $LABEL: runs daily at $(printf '%02d:%02d' "$HOUR" "$MINUTE")."
echo "Run now:   launchctl kickstart $DOMAIN/$LABEL"
echo "Logs:      ~/Library/Logs/ailearnings-agent/"
echo "Uninstall: $0 --uninstall"
