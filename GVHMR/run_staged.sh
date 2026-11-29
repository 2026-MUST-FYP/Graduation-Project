#!/usr/bin/env bash
# Run the two-player static-camera pipeline in separate processes.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "Usage: bash run_staged.sh VIDEO ORIGINAL_START NEW_OUTPUT_DIR" >&2
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIDEO="$(realpath "$1")"
START="$2"
OUT="$(realpath -m "$3")"
if [ -e "$OUT" ]; then echo "Output already exists: $OUT" >&2; exit 1; fi
mkdir -p "$OUT"
cd "$HERE/GVHMR"
for stage in track pose features predict export; do
  if [ "$stage" = track ]; then players=(near); else players=(near far); fi
  for player in "${players[@]}"; do
    echo "Running $stage: $player"
    python -B -u -m tools.demo.staged_badminton --stage "$stage" --video "$VIDEO" \
      --run-dir "$OUT" --player "$player" --prior "$HERE/inputs/prior_bbox_and_blur.csv" \
      --intrinsics "$HERE/inputs/intrinsics_ESTIMATED_1280x720.json" \
      --original-start "$START" --batch-size 1 2>&1 | tee "$OUT/${player}_${stage}.log"
  done
done
echo 'Combining players in the camera frame'
python -B -u -m tools.demo.combine_badminton --run-dir "$OUT" --video "$VIDEO" 2>&1 | tee "$OUT/combine.log"
