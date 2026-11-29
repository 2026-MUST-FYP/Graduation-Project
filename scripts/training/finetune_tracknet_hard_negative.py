"""Small, explicitly weakly supervised TrackNetV3 head adaptation.

Only known non-ball overlay regions are labeled. This does not train ball
locations or establish landing / line-call accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/TrackNet_best.pt')
parser.add_argument('--train-video', type=Path, default=ROOT / 'data/candidates/videos/match01_set1_rally01.mp4')
parser.add_argument('--holdout-video', type=Path, default=ROOT / 'data/candidates/videos/match01_set1_rally04.mp4')
parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/finetune')
parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
parser.add_argument('--epochs', type=int, default=2)
parser.add_argument('--seed', type=int, default=20261120)
parser.add_argument('--check-only', action='store_true', help='Check inputs and print the experiment plan without training')
args = parser.parse_args()
if args.epochs < 1:
    parser.error('--epochs must be positive')
if args.train_video.resolve() == args.holdout_video.resolve():
    parser.error('Train and holdout videos must be different files')
for path in (args.checkpoint, args.train_video, args.holdout_video):
    if not path.is_file():
        parser.error(f'Missing input: {path}')
if args.output_dir.resolve() == args.checkpoint.resolve().parent:
    parser.error('Keep experimental outputs separate from the input weight directory')
RUNTIME = ROOT / "scripts/tracknet_runtime"
sys.path.insert(0, str(RUNTIME))

from dataset import Shuttlecock_Trajectory_Dataset  # noqa: E402
from utils.general import get_model  # noqa: E402


SOURCE = args.checkpoint.resolve()
OUT = args.output_dir.resolve()
DEVICE = args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
SIZE = (512, 288)
FRAME_SIZE = (1280, 720)
THRESHOLD = 0.15
# Human-checked fixed graphics in R01. No ball annotation is inferred here.
NEGATIVE_BOXES = [(430, 25, 500, 95), (1045, 105, 1230, 195)]
VALIDATION_BOX = (1030, 95, 1245, 205)


def load_dataset(path: Path) -> Shuttlecock_Trajectory_Dataset:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No decodable frames: {path}")
    arr = np.stack(frames)
    if arr.shape[1:3] != (FRAME_SIZE[1], FRAME_SIZE[0]):
        raise ValueError(f"Unexpected video size {arr.shape}")
    median = np.median(arr[::7], axis=0).astype(np.uint8)
    return Shuttlecock_Trajectory_Dataset(
        seq_len=4, sliding_step=4, data_mode="heatmap", bg_mode="concat",
        frame_arr=arr, padding=True, median=median,
    )


def box_mask(boxes: list[tuple[int, int, int, int]]) -> torch.Tensor:
    mask = torch.zeros((1, 1, SIZE[1], SIZE[0]), dtype=torch.bool)
    for x1, y1, x2, y2 in boxes:
        a, c = round(x1 * SIZE[0] / FRAME_SIZE[0]), round(x2 * SIZE[0] / FRAME_SIZE[0])
        b, d = round(y1 * SIZE[1] / FRAME_SIZE[1]), round(y2 * SIZE[1] / FRAME_SIZE[1])
        mask[:, :, b:d, a:c] = True
    return mask.to(DEVICE)


def inputs(ds: Shuttlecock_Trajectory_Dataset, every: int) -> list[torch.Tensor]:
    return [torch.from_numpy(ds[i][1]).float().unsqueeze(0).to(DEVICE)
            for i in range(0, len(ds), every)]


def evaluate(model: torch.nn.Module, xs: list[torch.Tensor], mask: torch.Tensor,
             reference: list[torch.Tensor] | None = None):
    model.eval()
    outputs = []
    positive = total = 0
    means = []
    outside_drift = []
    outside_max = []
    with torch.no_grad():
        for i, x in enumerate(xs):
            y = model(x).detach()
            outputs.append(y.cpu())
            roi = y.masked_fill(~mask, 0).flatten(2).max(dim=2).values
            positive += int((roi > THRESHOLD).sum().item())
            total += roi.numel()
            means.append(float(roi.mean().item()))
            outside_max.append(float(y.masked_fill(mask, 0).flatten(2).max(dim=2).values.mean().item()))
            if reference is not None:
                ref = reference[i].to(DEVICE)
                outside_drift.append(float((y-ref).abs().masked_fill(mask, 0).mean().item()))
    return {
        "roi_positive_frames": positive,
        "sampled_frames": total,
        "roi_peak_mean": round(float(np.mean(means)), 6),
        "outside_peak_mean": round(float(np.mean(outside_max)), 6),
        "outside_mean_abs_drift": round(float(np.mean(outside_drift)), 6) if outside_drift else None,
    }, outputs


def main() -> None:
    if args.check_only:
        for label, path in [('train', args.train_video), ('holdout', args.holdout_video)]:
            cap = cv2.VideoCapture(str(path))
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if (width, height) != FRAME_SIZE or count < 4:
                raise ValueError(f'{label} must be a readable 1280x720 video with at least 4 frames')
        print(json.dumps({'checkpoint': str(SOURCE), 'train_video': str(args.train_video.resolve()),
                          'holdout_video': str(args.holdout_video.resolve()), 'device': DEVICE,
                          'epochs': args.epochs, 'updated_parameters': 'predictor only',
                          'negative_boxes_720p': NEGATIVE_BOXES, 'training_started': False}, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    ckpt = torch.load(SOURCE, map_location="cpu", weights_only=False)
    if ckpt["param_dict"]["seq_len"] != 4 or ckpt["param_dict"]["bg_mode"] != "concat":
        raise ValueError("Checkpoint preprocessing differs from the expected 4-frame concat mode")
    model = get_model("TrackNet", 4, "concat").to(DEVICE)
    model.load_state_dict(ckpt["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.predictor.parameters():
        p.requires_grad_(True)
    model.eval()  # Keep pretrained batch-normalization statistics fixed.

    print("Preparing R04 holdout", flush=True)
    val_ds = load_dataset(args.holdout_video)
    val_x = inputs(val_ds, every=2)
    val_mask = box_mask([VALIDATION_BOX])
    before, ref = evaluate(model, val_x, val_mask)
    del val_ds
    print("R04 before", before, flush=True)

    print("Preparing R01 hard negatives", flush=True)
    train_ds = load_dataset(args.train_video)
    train_x = inputs(train_ds, every=3)
    train_mask = box_mask(NEGATIVE_BOXES)
    del train_ds
    teacher = []
    with torch.no_grad():
        for x in train_x:
            teacher.append(model(x).detach())

    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=1e-4, weight_decay=0)
    steps = 0
    losses = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(train_x)).tolist()
        for j in order:
            y = model(train_x[j])
            peaks = torch.topk(y.masked_select(train_mask.expand_as(y)), k=128).values
            neg_loss = peaks.mean()
            outside = (~train_mask).float()
            preserve = (((y - teacher[j]) ** 2) * (1 + 20 * teacher[j]) * outside).mean()
            loss = neg_loss + 50 * preserve
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            losses.append(float(loss.item()))
        print(f"epoch {epoch + 1}: loss={np.mean(losses[-len(train_x):]):.6f}", flush=True)

    after, _ = evaluate(model, val_x, val_mask, ref)
    print("R04 after", after, flush=True)
    # This is an exploratory checkpoint, kept separate from production weights.
    new_ckpt = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "param_dict": ckpt["param_dict"],
        "fine_tune_note": {
        "type": "weakly supervised hard-negative head adaptation",
        "train_video": str(args.train_video.resolve()),
        "holdout_video": str(args.holdout_video.resolve()),
        "negative_boxes_720p": NEGATIVE_BOXES,
        "updated_parameters": "predictor only",
        "device": DEVICE,
        "steps": steps,
        },
    }
    output_model = OUT / "TrackNet_hard_negative_experimental.pt"
    torch.save(new_ckpt, output_model)
    result = {
        "source_checkpoint": str(SOURCE),
        "source_epoch": ckpt.get("epoch"),
        "device": DEVICE,
        "train_windows": len(train_x),
        "train_steps": steps,
        "negative_boxes_720p": NEGATIVE_BOXES,
        "holdout": str(args.holdout_video.resolve()),
        "epochs": args.epochs,
        "seed": args.seed,
        "threshold": THRESHOLD,
        "before": before,
        "after": after,
        "checkpoint": str(output_model),
        "limitation": "No per-frame shuttlecock ground truth; ROI false-positive metric is not tracking or IN/OUT accuracy.",
    }
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
