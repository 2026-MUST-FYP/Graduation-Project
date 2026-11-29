"""Build source-labelled clip manifests; downloading is an explicit optional step."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def seconds(value: str) -> int:
    h, m, s = map(int, value.split(":"))
    return 3600 * h + 60 * m + s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, default=ROOT / "data/shuttleset_filtered.json")
    parser.add_argument("--match-id", type=int, default=1)
    parser.add_argument("--set", dest="set_number", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/candidates")
    parser.add_argument("--download", action="store_true", help="Download selected public-video sections using yt-dlp and ffmpeg")
    parser.add_argument("--height", type=int, choices=[720, 1080], default=720)
    args = parser.parse_args()
    source = json.loads(args.source_json.read_text(encoding="utf-8"))
    selected = [r for r in source["records"] if r["match_id"] == args.match_id and r["set"] == args.set_number]
    if not selected:
        parser.error("No matching candidate rallies")
    if args.download and not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg before using --download")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in selected:
        start = max(0, seconds(r["hit_time"]) - 6)
        end = seconds(r["hit_time"]) + 8
        name = f"match{args.match_id:02d}_set{args.set_number}_rally{int(r['rally']):02d}.mp4"
        rows.append({
            "sample_id": f"M{args.match_id:02d}_S{args.set_number}_R{int(r['rally']):02d}",
            "video_file": f"videos/{name}", "source_video_url": r["match_video_url"],
            "clip_start_s": start, "clip_end_s": end, "last_hit_time": r["hit_time"],
            "last_hit_frame_source": r["hit_frame"], "shuttleset_category": r["category"],
            "shuttleset_candidate_call": r["candidate_in_out"],
            "shuttleset_landing_x": r["landing_x"], "shuttleset_landing_y": r["landing_y"],
            "source_csv": r["source_csv"], "source_rows": r["source_rows"],
            "contact_frame_local": "", "cork_x": "", "cork_y": "", "nearest_line": "",
            "verified_call": "", "review_status": "PENDING", "review_note": ""})
        if args.download:
            target = out / "videos" / name
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                continue
            subprocess.run([sys.executable, "-m", "yt_dlp", "--no-playlist",
                            "-f", f"bestvideo[ext=mp4][height<={args.height}]",
                            "--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts",
                            "-o", str(target), r["match_video_url"]], check=True)
    with (out / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "source_summary.json").write_text(json.dumps({
        "shuttleset_summary": source["summary"], "selected_match": selected[0]["match_folder"],
        "selected_set": args.set_number, "selected_clips": len(rows),
        "requested_max_height": args.height,
        "status": "source-labelled candidates; contact frame and cork contact are not verified"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} source-labelled candidates to {out}; downloading={args.download}")


if __name__ == "__main__":
    main()
