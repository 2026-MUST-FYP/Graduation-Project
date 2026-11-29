import argparse
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import subprocess


PACKAGE = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description='Screen ShuttleSet OUT and ground-winning rally candidates')
parser.add_argument('--source-root', type=Path, default=PACKAGE / 'data')
parser.add_argument('--output-json', type=Path, default=PACKAGE / 'runs/shuttleset_filtered.json')
args = parser.parse_args()
root = args.source_root.resolve()
data_root = root / "ShuttleSet" / "set"
meta = {row["video"]: row for row in csv.DictReader((data_root / "match.csv").open(encoding="utf-8-sig"))}
try:
    source_commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
except (subprocess.CalledProcessError, FileNotFoundError):
    source_commit = '45517f7d4cb936b03f3eabf939cc7959d39226fe' if root == (PACKAGE / 'data').resolve() else None


def number(value):
    value = value.strip()
    if not value:
        return None
    return int(float(value)) if float(value).is_integer() else float(value)


records = []
all_rallies = 0
for path in sorted(data_root.glob("*/set*.csv")):
    match = meta[path.parent.name]
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            groups[row["rally"]].append((line, row))
    all_rallies += len(groups)

    for rally, strokes in groups.items():
        hits = [(line, row) for line, row in strokes if row["lose_reason"].strip() in ("出界", "對手落地致勝")]
        if not hits:
            continue
        distinct = {(row["lose_reason"], row["win_reason"], row["ball_round"], row["frame_num"]) for _, row in hits}
        if len(distinct) != 1:
            raise ValueError(f"Conflicting selected labels: {path}, rally={rally}")
        line, row = hits[0]
        reason = row["lose_reason"].strip()
        records.append({
            "category": "出界" if reason == "出界" else "落地得分",
            "candidate_in_out": "OUT" if reason == "出界" else "IN_CANDIDATE",
            "match_id": int(match["id"]),
            "match_folder": path.parent.name,
            "set": int(path.stem.removeprefix("set")),
            "rally": number(rally),
            "strokes_in_rally": len(strokes),
            "last_shot_round": number(row["ball_round"]),
            "hit_frame": number(row["frame_num"]),
            "hit_time": row["time"],
            "hitter": row["player"],
            "landing_x": number(row["landing_x"]),
            "landing_y": number(row["landing_y"]),
            "lose_reason": reason,
            "win_reason": row["win_reason"].strip(),
            "source_csv": str(path.relative_to(root)),
            "source_rows": ",".join(str(n) for n, _ in hits),
            "match_video_url": match["url"].strip(),
        })

records.sort(key=lambda row: (row["match_id"], row["set"], row["rally"]))
counts = Counter(row["category"] for row in records)
summary = {
    "source_repository": "https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet",
    "source_commit": source_commit,
    "source_csv_files": len(list(data_root.glob("*/set*.csv"))),
    "matches": len(meta),
    "all_rallies_in_csv": all_rallies,
    "selected_rallies": len(records),
    "out_rallies": counts["出界"],
    "ground_win_rallies": counts["落地得分"],
    "duplicate_selected_rows_removed": sum(len(row["source_rows"].split(",")) - 1 for row in records),
    "missing_landing_coordinate": sum(row["landing_x"] is None or row["landing_y"] is None for row in records),
}
out = args.output_json.resolve()
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))

with out.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else ['match_id'])
    writer.writeheader()
    writer.writerows(records)
