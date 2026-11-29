"""Command entry for tracking, provisional court decisions and saved experiments."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def execute(script: str, *args: object, threshold: float = 0.15, cwd: Path = ROOT) -> None:
    env = dict(os.environ, TRACKNET_VIS_THRESH=str(threshold))
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                   cwd=cwd, env=env, check=True)


def absolute(path: str) -> Path:
    # Resolve user paths before subprocesses switch to the package directory.
    return Path(path).expanduser().resolve()


def court_settings(args: argparse.Namespace) -> dict:
    cfg = json.loads(absolute(args.config).read_text()) if args.config else {}
    points = args.court_points or cfg.get("court_points")
    if isinstance(points, list):
        points = ",".join(map(str, points))
    if not points or len(points.split(",")) != 8:
        raise ValueError("Provide --court-points with eight coordinates or --config.")
    values = [float(x) for x in points.split(",")]
    if not all(__import__("math").isfinite(x) for x in values):
        raise ValueError("Court coordinates must be finite.")
    return dict(points=points, mode=args.court_mode or cfg.get("court_mode", "singles"),
                ball=args.ball_uncertainty_px if args.ball_uncertainty_px is not None else cfg.get("ball_uncertainty_px", 6),
                line=args.line_uncertainty_px if args.line_uncertainty_px is not None else cfg.get("line_uncertainty_px", 2))


def track(args: argparse.Namespace, out: Path) -> Path:
    video = absolute(args.video)
    checkpoint = absolute(args.weights)
    if not video.is_file() or not checkpoint.is_file():
        raise ValueError("The input video and model checkpoint must exist.")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")
    cfg = json.loads(absolute(args.config).read_text()) if args.config else {}
    threshold = args.threshold if args.threshold is not None else cfg.get("threshold", 0.15)
    if not 0 < threshold < 1:
        raise ValueError("TrackNet threshold must lie between 0 and 1.")
    if args.output_video and (out / f"{video.stem}.mp4").resolve() == video:
        raise ValueError("Choose a separate output directory to avoid overwriting the input video.")
    extra = ["--output_video"] if args.output_video else []
    if args.roi:
        cfg = court_settings(args)
        extra += ["--roi_court_points", cfg["points"], "--roi_margin_px", args.roi_margin_px]
    execute("scripts/tracknet_runtime/predict.py", "--video_file", video,
            "--tracknet_file", checkpoint, "--save_dir", out,
            "--device", args.device, "--eval_mode", args.eval_mode,
            "--batch_size", args.batch_size, "--large_video", *extra,
            threshold=threshold)
    csv = out / f"{video.stem}_ball.csv"
    if not csv.is_file():
        raise RuntimeError(f"TrackNet did not write {csv}")
    return csv


def judge(args: argparse.Namespace, csv: Path, out: Path) -> None:
    cfg = court_settings(args)
    execute("scripts/line_judge/auto_judge.py", "--video", absolute(args.video),
            "--ball-csv", csv, "--court-points", cfg["points"],
            "--court-mode", cfg["mode"], "--ball-uncertainty-px", cfg["ball"],
            "--line-uncertainty-px", cfg["line"], "--output-dir", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["track", "judge", "analyze"]:
        p = commands.add_parser(name)
        p.add_argument("--video", required=True)
        p.add_argument("--output-dir", default=str(ROOT / "runs" / name))
        if name in ["track", "analyze"]:
            p.add_argument("--weights", default=str(ROOT / "weights/TrackNet_best.pt"))
            p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
            p.add_argument("--eval-mode", choices=["nonoverlap", "weight", "average"], default="nonoverlap")
            p.add_argument("--batch-size", type=int, default=4)
            p.add_argument("--threshold", type=float, help="Heatmap threshold; configuration value or 0.15 by default")
            p.add_argument("--output-video", action="store_true")
            p.add_argument("--roi", action="store_true", help="Optional court-neighbourhood heatmap constraint")
            p.add_argument("--roi-margin-px", type=int, default=80)
        if name == "judge":
            p.add_argument("--ball-csv", required=True)
        p.add_argument("--config", help="Court configuration JSON")
        p.add_argument("--court-points", help="Doubles outer corners TL,TR,BR,BL in input pixels")
        p.add_argument("--court-mode", choices=["singles", "doubles"])
        p.add_argument("--ball-uncertainty-px", type=float)
        p.add_argument("--line-uncertainty-px", type=float)
        if name == "analyze":
            p.add_argument("--with-players", action="store_true")
            p.add_argument("--with-fx", action="store_true", help="Requires --with-players")
            p.add_argument("--player-device", default="cpu", help="cpu, mps or CUDA device supported by Ultralytics")
    demo = commands.add_parser("demo", help="Generate and verify the three controlled decisions")
    demo.add_argument("--output-dir", default=str(ROOT / "runs/demo"))
    commands.add_parser("test", help="Run the existing court-decision unit tests")
    # Pass through options to the corresponding portable utility.
    routes = {"finetune": "scripts/training/finetune_tracknet_hard_negative.py",
              "screen": "scripts/data/prepare_shuttleset.py",
              "candidates": "scripts/data/build_candidates.py",
              "audit": "scripts/data/audit_clips.py",
              "review": "scripts/data/make_review_sheets.py"}
    for name in routes:
        commands.add_parser(name, add_help=False).add_argument("arguments", nargs=argparse.REMAINDER)
    # Parse utility arguments without letting the outer parser consume their flags.
    if len(sys.argv) > 1 and sys.argv[1] in routes:
        execute(routes[sys.argv[1]], *sys.argv[2:], cwd=Path.cwd())
        return
    args = parser.parse_args()
    if args.command == "test":
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"], cwd=ROOT, check=True)
        return
    out = absolute(args.output_dir)
    if args.command == "demo":
        sample = out / "input"
        execute("scripts/line_judge/make_synthetic_sample.py", "--output-dir", sample)
        execute("scripts/line_judge/auto_judge.py", "--video", sample / "judge_sample.mp4",
                "--ball-csv", sample / "judge_sample_ball.csv", "--court-points",
                "120,90,520,90,520,400,120,400", "--court-mode", "doubles", "--output-dir", out / "judge")
        expected = json.loads((sample / "expected.json").read_text())["cases"]
        actual = json.loads((out / "judge/line_judge_report.json").read_text())["candidates"]
        pairs = [(x["frame"], x["verdict"]) for x in actual]
        wanted = [(x["impact_frame"], x["expected"]) for x in expected]
        if pairs != wanted:
            raise RuntimeError(f"Controlled regression mismatch: {pairs} != {wanted}")
        print(f"Verified controlled cases: {pairs}. This is not real-match accuracy.")
        return
    if args.command == "analyze":
        court_settings(args)  # Fail before expensive inference if calibration is missing.
        if args.with_fx and not args.with_players:
            parser.error("--with-fx requires --with-players")
    if args.command in ["track", "analyze"]:
        csv = track(args, out / "track" if args.command == "analyze" else out)
        if args.command == "track":
            return
    else:
        csv = absolute(args.ball_csv)
    judge(args, csv, out / "judge" if args.command == "analyze" else out)
    if args.command == "analyze" and args.with_players:
        cfg = court_settings(args)
        execute("scripts/overlay/overlay_player_analytics.py", "--video_path", absolute(args.video),
                "--output_path", out / "players.mp4", "--ball_csv", csv,
                "--yolo_model", ROOT / "weights/yolov8s-pose.pt", "--tracker_cfg", "bytetrack.yaml",
                "--no_select_court_points", "--court_points", cfg["points"], "--device", args.player_device)
        if args.with_fx:
            execute("scripts/fx/video_fx_bullet_time.py", "--input", out / "players.mp4", "--output", out / "players_fx.mp4")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
