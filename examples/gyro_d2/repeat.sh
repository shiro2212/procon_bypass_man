#!/usr/bin/env bash
# Run each mode once, in separate foreground terminals on the Mac.
set -euo pipefail

if [[ $# != 2 || ! $1 =~ ^(mac|mac-precision|pi)$ || ! $2 =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*$ ]]; then
  echo "使い方  bash repeat.sh mac|mac-precision|pi user@host" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
login=$2
if [[ $1 == mac || $1 == mac-precision ]]; then
  python=$HOME/.pyenv/versions/3.10.3/bin/python3
  [[ -x $python ]] || python=python3
  echo "[D2] SSH時刻照合OKの後、Macの別ターミナルで実行してください。"
  printf 'bash %q pi %q\n' "$here/repeat.sh" "$login"
  if [[ $1 == mac-precision ]]; then
    echo "[D2] 精度優先の実験。横30〜45pxを12件に分けます。"
    exec "$python" -Bu "$here/point.py" --live --ssh "$login" --pick --repeat --profile precision
  fi
  exec "$python" -Bu "$here/point.py" --live --ssh "$login" --pick --repeat
fi

# The remote command is constant. Keep stdin/TTY available for sudo and Ctrl+C.
remote=$(cat <<'PI'
set -eu
cd "$HOME/pbm-zl-sneak"
pin=f30d1530eebe450b1cbf1ca431514b42b4040c42
point=''
for d in "$HOME"/pbm-point.????????; do
  [ -d "$d/.git" ] && [ ! -L "$d" ] || continue
  [ "$(git -C "$d" rev-parse --verify HEAD 2>/dev/null)" = "$pin" ] || continue
  git -C "$d" diff --quiet "$pin" -- || continue
  [ -f "$d/examples/gyro_d0/trial.sh" ] || continue
  point=$d
  break
done
if [ -z "$point" ]; then
  echo "[D2] 既存の指定座標版が見つからないため、専用ディレクトリに取得します。"
  point=$(mktemp -d "$HOME/pbm-point.XXXXXXXX")
  git clone -q --single-branch -b codex/pbm-gyro-d0 https://github.com/shiro2212/procon_bypass_man.git "$point"
  git -C "$point" checkout -q --detach "$pin"
fi
echo "[D2] 指定座標試験。終了はこの画面でCtrl+C。"
exec bash "$point/examples/gyro_d0/trial.sh" --aim-point
PI
)
exec ssh -t -oClearAllForwardings=yes -oForwardAgent=no -oForwardX11=no \
  -oStrictHostKeyChecking=yes -oUpdateHostKeys=no -oConnectTimeout=8 \
  -oServerAliveInterval=5 -oServerAliveCountMax=2 -- "$login" "$remote"
