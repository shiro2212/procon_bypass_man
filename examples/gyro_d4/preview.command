#!/bin/bash
# Mac video preview only. No Pi or controller required.
set -eu
if [[ $# != 0 ]]; then
  echo "BU113の映像表示専用です。引数を付けずに起動してください。" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
python="$HOME/.pyenv/versions/3.10.3/bin/python3"
[[ -x "$python" ]] || python=python3
exec "$python" -Bu "$here/preview.py" --live
