#!/usr/bin/env bash
# Install the Cammy user service and print the Hyprland / waybar snippets.
#
#   deploy/install.sh              install the unit (not started, not enabled)
#   deploy/install.sh --enable     also enable it and start it now
#   deploy/install.sh --uninstall  stop, disable and remove the unit
#
# It only touches ~/.config/systemd/user/cammy.service. Your Hyprland and
# waybar configs are never edited: the snippets are printed for you to paste.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
unit="$unit_dir/cammy.service"

if [[ "${1:-}" == "--uninstall" ]]; then
  systemctl --user disable --now cammy.service 2>/dev/null || true
  rm -f "$unit"
  systemctl --user daemon-reload
  echo "Removed $unit"
  exit 0
fi

uv_bin="$(command -v uv || true)"
if [[ -z "$uv_bin" ]]; then
  echo "uv not found in PATH (https://docs.astral.sh/uv/); it runs the backend." >&2
  exit 1
fi

mkdir -p "$unit_dir"
sed -e "s|@REPO@|$repo|g" -e "s|@UV@|$uv_bin|g" "$repo/deploy/cammy.service" > "$unit"
systemctl --user daemon-reload
echo "Installed $unit"

if [[ "${1:-}" == "--enable" ]]; then
  systemctl --user enable --now cammy.service
  echo "Enabled and started. Logs: journalctl --user -u cammy -f"
else
  echo "Not started. Start it with:  systemctl --user start cammy   (add --enable to start at login)"
fi

cat <<SNIPPETS

── Hyprland (paste into hyprland.conf or a conf.d file) ──
$(sed "s|@REPO@|$repo|g" "$repo/deploy/hyprland-snippet.conf")

── waybar (see deploy/waybar-module.jsonc and deploy/waybar-style.css) ──
SNIPPETS
