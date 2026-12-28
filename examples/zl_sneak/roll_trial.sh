#!/usr/bin/env bash
# One temporary session. The operator runs this in a terminal on the Pi.
set -euo pipefail
cd "$(dirname "$0")/../.."
ruby=/home/tommy/.rbenv/versions/3.0.1/bin/ruby
app=examples/zl_sneak/app.rb
unit=pbm.service
die() { echo "[ROLL] $*" >&2; exit 1; }
[[ $EUID != 0 ]] || die "sudo を付けずに起動してください。"
[[ -x $ruby ]] || die "Ruby 3.0.1 がありません。"
[[ $# -le 2 || ( $# == 3 && ${3:-} == --stopped-only ) ]] ||
  die "usage: bash $0 [PATTERN] [GP] [--stopped-only]"
id=${1:-layers}
gp=${2:-0}
priv=(sudo)
if [[ ${3:-} == --stopped-only ]]; then priv+=(-n); fi
options=(--roll "$id" --roll-gp "$gp")
if [[ $id != auto && $id != layers && $id != methods ]]; then options+=(--roll-lab); fi
"$ruby" -v
"$ruby" test/forward_roll_test.rb
exec 9>"$HOME/.pbm-zl-deploy.lock"
flock -n 9 || die "別の検証または切り替えが進行中です。"
# Ask sudo only for the actual command. --check validates the calibration
# and checks the development PID before we touch an active service.
"${priv[@]}" "$ruby" "$app" --check "${options[@]}"
status=$(systemctl show "$unit" --all -p LoadState -p ActiveState -p MainPID -p ControlPID) ||
  die "$unit の状態を取得できません。"
has_property() { grep -Fxq "$1" <<<"$status"; }
has_property LoadState=loaded || die "$unit を読み込めません。"
if has_property ActiveState=active; then
  [[ ${3:-} != --stopped-only ]] || die "$unit は稼働中です。停止せずに終了します。"
  state=active
elif has_property ActiveState=inactive || has_property ActiveState=failed; then
  has_property MainPID=0 && has_property ControlPID=0 ||
    die "$unit のプロセス停止を確認できません。"
  state=stopped
  echo "[ROLL] $unit は停止中です。サービスを変更せずに試験します。"
else
  die "$unit の状態が安定していません。systemctl status $unit を確認してください。"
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
"${priv[@]}" "$ruby" "$app" --run "${options[@]}" --roll-log 2>&1 >&3 | tee "$log" | awk '!/^ROLL,/ { print; fflush() }' >&2
