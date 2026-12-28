#!/usr/bin/env bash
# One temporary session. The operator runs this in a terminal on the Pi.
set -euo pipefail
cd "$(dirname "$0")/../.."
ruby=/home/tommy/.rbenv/versions/3.0.1/bin/ruby
app=examples/zl_sneak/app.rb
dir=tmp/zl_sneak
unit=pbm.service
die() { echo "[ROLL] $*" >&2; exit 1; }
[[ $EUID != 0 ]] || die "sudo を付けずに起動してください。"
[[ -x $ruby ]] || die "Ruby 3.0.1 がありません。"
[[ $# -le 2 ]] || die "usage: bash $0 [PATTERN] [GP]"
id=${1:-short3}
gp=${2:-0}
options=(--roll "$id" --roll-gp "$gp")
if [[ $id != auto ]]; then options+=(--roll-lab); fi
"$ruby" -v
"$ruby" test/forward_roll_test.rb
sudo -v
exec 9>"$HOME/.pbm-zl-deploy.lock"
flock -n 9 || die "別の検証または切り替えが進行中です。"
sudo test -s "$dir/full_tilt.json" || die "先に外周を測定してください。"
sudo "$ruby" "$app" --check "${options[@]}"
state=$(systemctl is-active "$unit" || true)
case $state in
  active|inactive) ;;
  *) die "サービスの状態を確認してください。$state" ;;
esac
if sudo test -f "$dir/pbm_pid"; then
  pid=$(sudo cat "$dir/pbm_pid")
  if [[ $pid =~ ^[1-9][0-9]*$ ]] && sudo kill -0 "$pid" 2>/dev/null; then
    die "手動版を終了してください。"
  fi
fi
umask 077
mkdir -p "$HOME/pbm-roll-logs"
log=$(mktemp "$HOME/pbm-roll-logs/roll-GP$gp-XXXXXXXX")
restore() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM HUP
  if [[ $state == active ]]; then
    sudo systemctl start "$unit" && systemctl is-active --quiet "$unit" ||
      die "元のサービスの再開を確認できません。sudo systemctl start pbm.service を確認してください。"
  fi
  echo "[ROLL] 終了。ログ $log"
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
if [[ $state == active ]]; then sudo systemctl stop "$unit"; fi
echo "[ROLL] 手動試験を Ctrl+C で終了。ログ $log"
# The Ruby producer uses nonblocking writes. Only selection changes and other
# non-sample lines are echoed to the terminal. Preserve unfiltered timestamps.
exec 3>&1
sudo "$ruby" "$app" --run "${options[@]}" --roll-log 2>&1 >&3 | tee "$log" | awk '!/^ROLL,/ { print; fflush() }' >&2
