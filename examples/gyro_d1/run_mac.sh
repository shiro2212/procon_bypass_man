#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ "${1:-}" != --live || "$#" -gt 2 || ( "$#" -eq 2 && "$2" != --repeat && "$2" != --low-strength && "$2" != --threshold && "$2" != --micro && "$2" != --repeat-three && "$2" != --vertical ) ]]; then
  echo 'BU113による計測を開始するには run_mac.sh --live （2周は --live --repeat、低強度は --live --low-strength、境界は --live --threshold、微調整は --live --micro、3件反復は --live --repeat-three、縦は --live --vertical）を実行してください。' >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
for py in "$HOME/.pyenv/versions/3.10.3/bin/python3" "$(command -v python3 || true)"; do
  if [[ -x "$py" ]] && "$py" -B -c 'import AVFoundation, Quartz, cv2, numpy' 2>/dev/null; then
    exec "$py" -Bu measure.py "$@"
  fi
done
echo 'AVFoundation、Quartz、OpenCV、NumPy が使えるPythonが見つかりません。' >&2
exit 1
