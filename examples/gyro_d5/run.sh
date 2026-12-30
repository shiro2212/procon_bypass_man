#!/usr/bin/env bash
# Both foreground terminals are launched from the same Mac checkout.
set -euo pipefail
usage() {
  echo "使い方  bash run.sh check | mac user@host | pi user@host" >&2
  exit 2
}
die() { echo "[D5] $*" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd -P)
python=$HOME/.pyenv/versions/3.10.3/bin/python3
[[ -x $python ]] || python=python3
if [[ $# == 1 && $1 == check ]]; then
  exec "$python" -Bu "$here/live.py" --check
fi
[[ $# == 2 && ( $1 == mac || $1 == pi ) ]] || usage
login=$2
[[ $login =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*$ ]] || usage

root=$(cd "$here/../.." && pwd -P)
[[ -O $root && -O $root/.git && ! -L $root/.git && ! -L $0 ]] || die "開発ツリーの所有者を確認してください。"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
local_git() { git -C "$root" -c "safe.directory=$root" "$@"; }
branch=codex/pbm-gyro-d0
[[ $(local_git symbolic-ref -q --short HEAD) == "$branch" ]] || die "開発ブランチ $branch を使ってください。"
pin=$(local_git rev-parse --verify 'HEAD^{commit}')
[[ $pin =~ ^[0-9a-f]{40}$ ]] || die "コミットを特定できません。"
local_git diff --quiet --no-ext-diff "$pin" -- &&
  local_git diff --quiet --cached --no-ext-diff "$pin" -- ||
  die "変更のない開発ブランチで試してください。"
local_git ls-files --error-unmatch -- examples/gyro_d5/{live.py,run.sh} >/dev/null ||
  die "D5の起動ファイルを確認してください。"
extra=$(local_git ls-files --others -- 'examples/*.py' 'examples/*.so')
[[ -z $extra ]] || die "examples 内に未登録のコードがあります。"
if [[ $1 == mac ]]; then
  exec "$python" -Bu "$here/live.py" --practice --live --ssh "$login"
fi

# Interpolate only the checked commit hash. No reused checkout or service install.
remote="pin=$pin
$(cat <<'PI'
set -eu
umask 077
cd "$HOME/pbm-zl-sneak"
clone=$(mktemp -d "$HOME/pbm-d5.XXXXXXXX")
echo "[D5] 試験専用の作業場所 $clone"
git clone -q --no-checkout --single-branch -b codex/pbm-gyro-d0 https://github.com/shiro2212/procon_bypass_man.git "$clone"
git -C "$clone" merge-base --is-ancestor "$pin" HEAD
git -C "$clone" checkout -q --detach "$pin"
[ "$(git -C "$clone" rev-parse --verify HEAD)" = "$pin" ]
git -C "$clone" diff --quiet --no-ext-diff "$pin" --
extra=$(git -C "$clone" ls-files --others)
[ -z "$extra" ]
echo "[D5] 試し撃ち専用。終了はこの端末で Ctrl+C。"
exec bash "$clone/examples/gyro_d0/trial.sh" --follow-yellow
PI
)"
exec ssh -t -oClearAllForwardings=yes -oForwardAgent=no -oForwardX11=no \
  -oStrictHostKeyChecking=yes -oUpdateHostKeys=no -oConnectTimeout=8 \
  -oServerAliveInterval=5 -oServerAliveCountMax=2 -- "$login" "$remote"
