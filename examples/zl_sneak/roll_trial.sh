#!/usr/bin/env bash
# One temporary session. The operator runs this in a terminal on the Pi.
set -euo pipefail
cd "$(dirname "$0")/../.."
ruby=/home/tommy/.rbenv/versions/3.0.1/bin/ruby
app=examples/zl_sneak/app.rb
unit=pbm.service
die() { echo "[ROLL] $*" >&2; exit 1; }
summary=examples/zl_sneak/roll_summary.awk
require_summary() { [[ -r $summary ]] || die "roll_summary.awk がありません。"; }
# An existing session can be inspected without sudo, Ruby or the deploy lock.
if [[ ${1:-} == summary ]]; then
  [[ $# -le 2 ]] || die "usage: bash $0 summary [LOG]"
  require_summary
  log=${2:-}
  if [[ -z $log ]]; then
    for file in "$HOME"/pbm-roll-logs/roll-GP*; do
      if [[ -f $file && ( -z $log || $file -nt $log ) ]]; then log=$file; fi
    done
  fi
  [[ -f $log && -r $log ]] || die "試験ログが見つかりません。"
  echo "[ROLL] ${log##*/} / 直近12件と全件集計（PBM出力、ゲーム内の成否は未判定）"
  LC_ALL=C awk -f "$summary" < "$log"
  exit
fi
[[ $EUID != 0 ]] || die "sudo を付けずに起動してください。"
[[ -x $ruby ]] || die "Ruby 3.0.1 がありません。"
usage() { die "usage: bash $0 [PATTERN] [GP] [--stopped-only] [--roll-log] [--reject | --no-reject] [--no-tansan | --tansan-frames=N | --tansan-legacy]"; }
id=layers
gp=0
if [[ $# -gt 0 && $1 != -* ]]; then id=${1:-layers}; shift; fi
if [[ $# -gt 0 && $1 != -* ]]; then gp=${1:-0}; shift; fi
[[ $id =~ ^[a-zA-Z0-9_-]{1,48}$ && $gp =~ ^[0-9]+$ ]] || usage
stopped_only=0
roll_log=0
reject_option=
tansan_option=
for flag in "$@"; do
  case "$flag" in
    --stopped-only) [[ $stopped_only == 0 ]] || usage; stopped_only=1 ;;
    --roll-log) [[ $roll_log == 0 ]] || usage; roll_log=1 ;;
    --no-tansan|--tansan-legacy|--tansan-frames=*)
      [[ -z $tansan_option ]] || usage
      [[ $flag == --no-tansan || $flag == --tansan-legacy || $flag =~ ^--tansan-frames=([1-9]|[1-9][0-9]|1[01][0-9]|120)$ ]] || usage
      tansan_option=$flag
      ;;
    --reject|--no-reject)
      [[ -z $reject_option ]] || usage
      reject_option="--roll-${flag#--}"
      ;;
    *) usage ;;
  esac
done
if [[ $roll_log == 1 ]]; then require_summary; fi
priv=(sudo)
if [[ $stopped_only == 1 ]]; then priv+=(-n); fi
options=(--roll "$id" --roll-gp "$gp")
case $id in
  auto|layers|methods|narrow|aimstop|powerstop) ;;
  *) options+=(--roll-lab) ;;
esac
if [[ -n $reject_option ]]; then options+=("$reject_option"); fi
if [[ -n $tansan_option ]]; then options+=("$tansan_option"); fi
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
  [[ $stopped_only == 0 ]] || die "$unit は稼働中です。停止せずに終了します。"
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
log=
if [[ $roll_log == 1 ]]; then
  mkdir -p "$HOME/pbm-roll-logs"
  log=$(mktemp "$HOME/pbm-roll-logs/roll-GP$gp-XXXXXXXX")
fi
restore() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM HUP
  if [[ $state == active ]]; then
    sudo systemctl start "$unit" && systemctl is-active --quiet "$unit" ||
      die "元のサービスの再開を確認できません。sudo systemctl start pbm.service を確認してください。"
  fi
  echo "[ROLL] 終了。${log:+ログ $log}"
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
if [[ $state == active ]]; then sudo systemctl stop "$unit"; fi
echo "[ROLL] 手動試験を Ctrl+C で終了。${log:+ログ $log}"
if [[ $roll_log == 1 ]]; then
  # Preserve raw timestamps. Summarize on a separate pipe after the log copy.
  exec 3>&1
  "${priv[@]}" "$ruby" "$app" --run "${options[@]}" --roll-log 2>&1 >&3 | tee "$log" | LC_ALL=C awk -v live=1 -f "$summary" >&2
else
  # Keep errors visible and the EXIT trap active without a tracing pipeline.
  "${priv[@]}" "$ruby" "$app" --run "${options[@]}"
fi
