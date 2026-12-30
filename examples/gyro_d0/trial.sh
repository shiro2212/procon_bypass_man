#!/usr/bin/env bash
# Temporary foreground Pi session, never install anything into the service.
set -euo pipefail
umask 077
profile=$PWD/tmp/zl_sneak
cd "$(dirname "$0")/../.."
unit=pbm.service
ruby=$HOME/.rbenv/versions/3.0.1/bin/ruby
app=examples/gyro_d0/app.rb
summary=examples/gyro_d0/summary.rb
die() { echo "[D0] $*" >&2; exit 1; }
[[ $EUID != 0 ]] || die "sudo を付けずに起動してください。"
[[ -x $ruby ]] || die "PBMと同じRuby 3.0.1が必要です。"
if [[ ${1:-} == summary ]]; then
  log=${2:-}
  if [[ -z $log ]]; then
    for f in "$HOME"/pbm-gyro-logs/d0-*; do
      if [[ -f $f && ( -z $log || $f -nt $log ) ]]; then log=$f; fi
    done
  fi
  [[ -f $log ]] || die "ログが見つかりません。"
  exec "$ruby" "$summary" "$log"
fi

"$ruby" test/gyro_d0_test.rb
if [[ ${1:-} == --follow-yellow ]]; then
  "$ruby" test/gyro_d5_follow_test.rb
fi
exec 9>"$HOME/.pbm-zl-deploy.lock"
flock -n 9 || die "別のPBM試験または切り替え中です。"
# Validate the actual gems, hook, options and calibration before
# touching the service. The profile is read-only and never copied into Git.
sudo "$ruby" "$app" --check "$profile" "$@"
query() {
  status=$(systemctl show "$unit" --all -p LoadState -p ActiveState -p MainPID -p ControlPID) ||
    die "サービス状態を取得できません。"
  grep -Fxq LoadState=loaded <<<"$status" &&
    grep -Eq '^MainPID=[0-9]+$' <<<"$status" &&
    grep -Fxq ControlPID=0 <<<"$status" || die "pbm.service とそのPIDを確認してください。"
}
active() { grep -Fxq ActiveState=active <<<"$status"; }
stopped() {
  grep -Eq '^ActiveState=(inactive|failed)$' <<<"$status" &&
    grep -Fxq MainPID=0 <<<"$status" && grep -Fxq ControlPID=0 <<<"$status"
}
query
restart=0
if active; then
  grep -Eq '^MainPID=[1-9][0-9]*$' <<<"$status" || die "サービスのPIDを確認できません。"
  restart=1
elif ! stopped; then
  die "サービスが切り替え中か、プロセスが残っています。"
fi
mkdir -p "$HOME/pbm-gyro-logs"
log=$(mktemp "$HOME/pbm-gyro-logs/d0-XXXXXXXX")
gate=""
finish() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM HUP
  if [[ -n $gate && -p $gate && ! -L $gate ]]; then
    rm -f -- "$gate" || { echo "[D2] 試験用FIFOを削除できません。" >&2; rc=1; }
  fi
  if [[ $restart == 1 ]]; then
    if sudo systemctl start "$unit" && systemctl is-active --quiet "$unit"; then
      echo "[D0] pbm.service を再開しました。"
    else
      echo "[D0] 復帰を確認できません。sudo systemctl start pbm.service を確認してください。" >&2
      rc=1
    fi
  fi
  echo "[D0] ログ $log"
  if ! "$ruby" "$summary" "$log"; then
    echo "[D0] 記録または書き込みに問題があります。合格扱いにせず確認してください。" >&2
    if [[ $rc == 0 ]]; then rc=1; fi
  fi
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if [[ ( ${1:-} == --follow-yellow || ${1:-} == --aim-point || ${1:-} == --gate-test || ${1:-} == --trim-test || ${1:-} == --trim-duo ) && $# == 1 ]]; then
  # Only the unprivileged owner creates or removes the sibling FIFO.
  suffix=gate
  if [[ $1 == --follow-yellow ]]; then suffix=follow; fi
  if [[ $1 == --aim-point ]]; then suffix=point; fi
  if [[ $1 == --trim-test ]]; then suffix=trim; fi
  if [[ $1 == --trim-duo ]]; then suffix=duo; fi
  mkfifo -m 600 "$log.$suffix" || die "試験用FIFOを作成できません。"
  gate=$log.$suffix
  set -- "$1" "$gate"
fi
if [[ $restart == 1 ]]; then
  sudo systemctl stop "$unit"
  query
  stopped || die "サービス停止を確認できません。"
fi
echo "[D0] 試し撃ち専用。ジャイロON、最初に2秒静置。中止と復帰は Ctrl+C。"
# Only the unprivileged reader opens the file. Drain the pipe on Ctrl+C.
# All slow console/file work is downstream of the nonblocking write.
exec 3>&1
sudo "$ruby" "$app" --run "$profile" "$@" 2>&1 >&3 | (
  trap '' INT TERM HUP
  "$ruby" examples/gyro_d0/record.rb "$log" "${1:-}"
)
