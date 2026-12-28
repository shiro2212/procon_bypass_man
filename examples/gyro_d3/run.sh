#!/usr/bin/env bash
# Separate foreground terminals. No saved login, no service installation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
python="$HOME/.pyenv/versions/3.10.3/bin/python3"
[[ -x "$python" ]] || python=python3

usage() {
  echo "Macで bash run.sh check | logs | preview | preview-edges | mac user@host | mac-edges user@host | pi user@host" >&2
  exit 2
}
case "${1:-}" in
  logs)
    [[ $# == 1 ]] || usage
    exec "$python" -Bu "$here/recording_check.py" ;;
  check)
    shift
    exec "$python" -Bu "$here/recording_check.py" --pick "$@" ;;
  preview|preview-edges)
    [[ $# == 1 ]] || usage
    if [[ $1 == preview-edges ]]; then
      exec "$python" -Bu "$here/balloon_click.py" --live --preview --edges
    fi
    exec "$python" -Bu "$here/balloon_click.py" --live --preview ;;
  mac|mac-edges|pi)
    [[ $# == 2 && $2 =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*$ ]] || usage
    if [[ $1 == pi ]]; then
      exec bash "$here/../gyro_d2/repeat.sh" pi "$2"
    fi
    echo "[D3] SSH時刻照合OKの後、Macの別端末で次の1行を実行してください。"
    printf 'bash %q pi %q\n' "$here/run.sh" "$2"
    if [[ $1 == mac-edges ]]; then
      exec "$python" -Bu "$here/balloon_click.py" --live --ssh "$2" --edges
    fi
    exec "$python" -Bu "$here/balloon_click.py" --live --ssh "$2" ;;
  *) usage ;;
esac
