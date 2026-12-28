#!/usr/bin/env bash
# Run as the owner of the Raspberry Pi checkout, not with sudo.
set -euo pipefail
cd "$(dirname "$0")/../.."
unit=pbm.service
base=/opt/pbm-zl-sneak
system=/etc/systemd/system
override=$system/pbm.service.d/90-zl-sneak.conf
wants=$system/multi-user.target.wants/pbm.service
ruby=$HOME/.rbenv/versions/3.0.1/bin/ruby
runtime=tmp/zl_sneak

die() { echo "PBM: $*" >&2; exit 1; }
[[ $EUID != 0 ]] || die "sudo を付けずに実行してください。"
branch=codex/zl-sneak-dacan
roll_options=()
if [[ ${1:-} == roll ]]; then
  [[ $# == 3 && $2 =~ ^(layers|methods|short|short3|instant|common|fixed|auto|gp(0|3|6|10|20|29|30|57))$ &&
     $3 =~ ^(0|3|6|10|20|29|30|57)$ ]] || die "usage: bash $0 roll PATTERN GP"
  branch=codex/pbm-forward-roll
  roll_options=(--roll "$2" --roll-gp "$3")
elif [[ $# != 0 && ! ( $# == 1 && $1 == rollback ) ]]; then
  die "usage: bash $0 [rollback | roll PATTERN GP]"
fi
sudo -v
exec 9>"$HOME/.pbm-zl-deploy.lock"
flock -n 9 || die "別の切り替えが進行中です。"

# Only touch the override and boot link created by this installer.
restore() {
  local dir=$1
  sudo systemctl stop "$unit"
  if sudo test -f "$dir/previous.conf"; then
    sudo install -m 0644 "$dir/previous.conf" "$override"
  else
    sudo rm -f "$override"
  fi
  if sudo test -f "$dir/boot-link" && [[ $(readlink "$wants" || true) == "$(sudo cat "$dir/boot-link")" ]]; then
    sudo rm -f "$wants"
  fi
  sudo systemctl daemon-reload
  if sudo test -f "$dir/was-active"; then
    sudo systemctl start "$unit"
  fi
  echo "PBM: 直前のサービス設定に戻しました。"
}

if [[ ${1:-} == rollback ]]; then
  [[ -f $override ]] || die "切り替え済みの設定がありません。"
  release=$(sed -n 's/^WorkingDirectory=//p' "$override")
  [[ $release =~ ^/opt/pbm-zl-sneak/[a-f0-9]+\.[a-zA-Z0-9]+$ ]] || die "起動先が異なります。"
  sudo cmp -s "$release/service.conf" "$override" || die "設定が変更されています。"
  restore "$release"
  exit 0
fi

[[ $ruby =~ ^/[a-zA-Z0-9/._-]+$ && -x $ruby ]] || die "Ruby 3.0.1 を確認してください。"
[[ $(git rev-parse --abbrev-ref HEAD) == "$branch" ]] || die "ブランチを確認してください。"
git diff --quiet HEAD -- || die "未コミットの変更があります。"
head=$(git rev-parse HEAD)
[[ $head == "$(git rev-parse "origin/$branch")" ]] || die "先に git pull --ff-only を実行してください。"
fragment=$(systemctl show -p FragmentPath --value "$unit")
[[ -f $fragment ]] || die "既存の pbm.service が見つかりません。"
if [[ -e $override || -L $override ]]; then
  previous=$(sed -n 's/^WorkingDirectory=//p' "$override")
  [[ $previous =~ ^/opt/pbm-zl-sneak/[a-f0-9]+\.[a-zA-Z0-9]+$ ]] &&
    sudo cmp -s "$previous/service.conf" "$override" || die "既存の設定を上書きできません。"
fi
if sudo test -f "$runtime/pbm_pid"; then
  pid=$(sudo cat "$runtime/pbm_pid")
  if [[ $pid =~ ^[1-9][0-9]*$ ]] && sudo kill -0 "$pid" 2>/dev/null; then
    die "手動版を Ctrl+C で停止してから実行してください。"
  fi
fi
[[ -d $base ]] || sudo install -d -m 0755 "$base"
release=$(sudo mktemp -d "$base/${head:0:12}.XXXXXXXX")
echo "PBM: $release"
git archive --format=tar "$head" | sudo tar -x --no-same-owner -C "$release"
sudo install -d -m 0700 "$release/$runtime"
for file in full_tilt.json sneak_speed.json; do
  if sudo test -f "$runtime/$file"; then
    sudo test ! -L "$runtime/$file" || die "測定ファイルのリンクを確認してください。"
    sudo install -m 0600 "$runtime/$file" "$release/$runtime/$file"
  fi
done
sudo test -s "$release/$runtime/full_tilt.json" || die "左スティックの外周データがありません。"
sudo "$ruby" "$release/examples/zl_sneak/app.rb" --check ${roll_options[@]+"${roll_options[@]}"}
sudo systemctl cat "$unit" | sudo tee "$release/previous-unit.txt" >/dev/null
if [[ -f $override ]]; then sudo cp "$override" "$release/previous.conf"; fi
if systemctl is-active --quiet "$unit"; then sudo touch "$release/was-active"; fi
sudo tee "$release/service.conf" >/dev/null <<UNIT
[Service]
WorkingDirectory=$release
ExecStart=
ExecStart=$ruby $release/examples/zl_sneak/app.rb --run${roll_options[*]:+ ${roll_options[*]}}
KillMode=mixed
UNIT

undo_on_failure() {
  local rc=$?
  trap - EXIT INT TERM HUP
  echo "PBM: 切り替え失敗。起動ログ $release/$runtime/app.log" >&2
  restore "$release"
  exit "$rc"
}
[[ -d $system/pbm.service.d ]] || sudo install -d -m 0755 "$system/pbm.service.d"
trap undo_on_failure EXIT
trap 'exit 130' INT TERM HUP
sudo systemctl stop "$unit"
sudo install -m 0644 "$release/service.conf" "$override"
if [[ $(systemctl is-enabled "$unit" || true) != enabled ]]; then
  [[ -d $system/multi-user.target.wants ]] || sudo install -d -m 0755 "$system/multi-user.target.wants"
  [[ ! -e $wants && ! -L $wants ]] || die "既存の自動起動リンクを確認してください。"
  echo "$fragment" | sudo tee "$release/boot-link" >/dev/null
  sudo ln -s "$fragment" "$wants"
fi
sudo systemctl daemon-reload
[[ $(systemctl show -p WorkingDirectory --value "$unit") == "$release" ]] || die "起動先が異なります。"
systemctl is-enabled --quiet "$unit" || die "自動起動を確認できません。"
sudo systemctl start "$unit"
echo "PBM: USB接続を確認中。Switchとプロコンの電源、USBケーブルを確認してください。"
for ((i=0; i<60; i++)); do
  systemctl is-active --quiet "$unit" || die "サービスが停止しました。"
  if sudo grep -Fq 'BYPASSプロセスでgraceful shutdownの準備ができました' "$release/$runtime/app.log"; then
    sleep 2
    systemctl is-active --quiet "$unit" || die "接続後に停止しました。"
    main=$(systemctl show -p MainPID --value "$unit")
    [[ $main != 0 && $main == "$(sudo cat "$release/$runtime/pbm_pid")" ]] || die "PIDが一致しません。"
    trap - EXIT INT TERM HUP
    echo "PBM PRODUCTION OK  commit=$head  pid=$main"
    exit 0
  fi
  sleep 1
done
die "USB中継の開始を確認できませんでした。"
