#!/usr/bin/env bash
# Usage: scripts/run_all.sh INPUT.mp4 OUTPUT.mp4   (input: 1280x720, 60fps, with audio)
# Resumable: finished segments in work/seg are kept. Use a new WORK folder per video.
set -euo pipefail
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); S=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$S/../work}; PY=$(command -v "${PYTHON:-python3}")
export OPENVINO_TELEMETRY=0
mkdir -p "$WORK"/{m,cal,seg} "$(dirname "$OUT")"; cd "$WORK"
for f in realesr-general-x4v3 realesr-general-wdn-x4v3; do
  [ -f m/$f.pth ] || { curl -fL -o m/$f.tmp https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/$f.pth; mv m/$f.tmp m/$f.pth; }
done
[ -f m/g100.xml ] || "$PY" "$S/convert_model.py"
if [ ! -f m/q100.xml ]; then
  ffmpeg -v error -y -i "$IN" -vf fps=1/2,scale=960:540:flags=lanczos cal/%03d.png
  "$PY" "$S/quantize.py"
fi
[ -f dup.npy ] || "$PY" "$S/find_dups.py" "$IN"
N=$("$PY" -c "import numpy as np;print(len(np.load('dup.npy')))")
: > seg/list.txt
for ((a=0;a<N;a+=480)); do
  b=$((a+480<N?a+480:N)); o=$(printf 'seg/s%06d.mp4' "$a")
  [ -f "$o" ] || "$PY" "$S/upscale.py" "$IN" "$a" "$b" "$o"
  echo "file '$(basename "$o")'" >> seg/list.txt
done
ffmpeg -v error -y -f concat -safe 0 -i seg/list.txt -i "$IN" -map 0:v -map 1:a -c copy -movflags +faststart "$OUT"
echo "Done: $OUT"
