"""Read-only comparison of the already saved 392, 518, and 714 clip depths."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shuttle_diagnostic import local

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "outputs/shuttle_diagnostic_20261016"
CONTROLS = ROOT / "outputs/shuttle_background_control_20261016/control_points.csv"
OUT = ROOT / "outputs/shuttle_near_native_20261020"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "median_m": float(np.median(values)),
        "median_abs_m": float(np.median(np.abs(values))),
        "p90_abs_m": float(np.percentile(np.abs(values), 90)),
        "min_m": float(values.min()),
        "max_m": float(values.max()),
        "negative_count": int((values < 0).sum()),
    }


def main():
    state = json.loads((OUT / "inference_status.json").read_text(encoding="utf-8"))
    assert state["status"] == "success"
    with np.load(OLD / "selected32_inputs_baseline.npz", allow_pickle=False) as source:
        ids = source["frame_indices"]
        xy = source["xy"]
        rgb = source["rgb"]
    assert np.array_equal(ids, np.arange(187, 219))

    groups = {}
    for size in (392, 518, 714):
        path = (OLD if size != 714 else OUT) / f"depths_{size}_clip32.npz"
        with np.load(path, allow_pickle=False) as source:
            assert np.array_equal(source["frame_indices"], ids)
            depth = source["depths"]
        assert depth.shape == (32, 720, 1280)
        assert np.isfinite(depth).all() and (depth >= 0).all()
        groups[size] = depth

    with CONTROLS.open(encoding="utf-8-sig", newline="") as stream:
        control_rows = list(csv.DictReader(stream))
    controls = {
        int(row["frame"]): (int(row["control_x"]), int(row["control_y"]))
        for row in control_rows if row["primary"] == "True"
    }
    assert set(controls) == set(map(int, ids))

    rows = []
    for slot, frame in enumerate(ids):
        frame = int(frame)
        ball_x, ball_y = map(int, xy[slot])
        ctrl_x, ctrl_y = controls[frame]
        row = {
            "frame": frame, "time_s": frame / 30,
            "clear18": 200 <= frame <= 217,
            "ball_x": ball_x, "ball_y": ball_y,
            "control_x": ctrl_x, "control_y": ctrl_y,
        }
        for size, depths in groups.items():
            ball, _ = local(depths[slot], ball_x, ball_y)
            control, _ = local(depths[slot], ctrl_x, ctrl_y)
            prefix = str(size)
            row[f"{prefix}_center_m"] = ball["center_m"]
            row[f"{prefix}_bg_quadratic5_9_m"] = ball["bg_quadratic5_9_at_center_m"]
            row[f"{prefix}_ball_residual_m"] = ball["center_minus_quadratic5_9_m"]
            row[f"{prefix}_control_residual_m"] = control["center_minus_quadratic5_9_m"]
            row[f"{prefix}_ball_minus_control_abs_m"] = (
                abs(ball["center_minus_quadratic5_9_m"])
                - abs(control["center_minus_quadratic5_9_m"])
            )
        row["714_minus_518_center_m"] = row["714_center_m"] - row["518_center_m"]
        row["714_minus_518_bg_m"] = row["714_bg_quadratic5_9_m"] - row["518_bg_quadratic5_9_m"]
        row["714_minus_518_ball_residual_m"] = (
            row["714_ball_residual_m"] - row["518_ball_residual_m"]
        )
        rows.append(row)
    write_csv(OUT / "paired_frame_comparison.csv", rows)

    result = {
        "configuration": {
            "frames": "187..218 inclusive", "fps": 30, "source_wh": [1280, 720],
            "network_input_wh": {"392": [700, 392], "518": [924, 518], "714": [1274, 714]},
            "model": "official Metric Small vits, FP32",
            "background": "5..9 source-pixel annulus quadratic fit at center",
            "control": "same RGB-only selected primary no-shuttle point as prior negative-control experiment",
        },
        "subsets": {},
    }
    for subset, selected in (("all32", rows), ("clear18", [r for r in rows if r["clear18"]])):
        data = {}
        for size in (392, 518, 714):
            prefix = str(size)
            ball = np.array([r[f"{prefix}_ball_residual_m"] for r in selected])
            ctrl = np.array([r[f"{prefix}_control_residual_m"] for r in selected])
            data[prefix] = {
                "center": summary([r[f"{prefix}_center_m"] for r in selected]),
                "ball_residual": summary(ball),
                "control_residual": summary(ctrl),
                "paired_abs_ball_minus_control": summary(np.abs(ball) - np.abs(ctrl)),
                "ball_abs_exceeds_control_count": int((np.abs(ball) > np.abs(ctrl)).sum()),
                "ball_more_negative_count": int((ball < ctrl).sum()),
            }
        data["714_minus_518"] = {
            "center": summary([r["714_minus_518_center_m"] for r in selected]),
            "background": summary([r["714_minus_518_bg_m"] for r in selected]),
            "ball_residual": summary([r["714_minus_518_ball_residual_m"] for r in selected]),
        }
        result["subsets"][subset] = data
    (OUT / "comparison_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    colors = {392: "#0072b2", 518: "#d55e00", 714: "#009e73"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")
    for size in (392, 518, 714):
        for axis, suffix in zip(
            axes, ("center_m", "bg_quadratic5_9_m", "ball_residual_m")
        ):
            axis.plot(ids, [r[f"{size}_{suffix}"] for r in rows], ".-", color=colors[size], label=f"{size}_clip")
    for axis in axes:
        axis.axvspan(199.5, 217.5, color="#93c572", alpha=0.12)
        axis.grid(alpha=0.2)
        axis.legend(ncol=3)
        axis.set_ylabel("m")
    axes[0].set_title("VDA Metric Small, same 32-frame clip: shuttle point depth")
    axes[1].set_title("Nearby quadratic background estimate at shuttle point")
    axes[2].set_title("Shuttle point minus local fitted background (not ground-truth error)")
    axes[2].axhline(0, color="black", linewidth=0.6)
    axes[2].set_xlabel("Original video frame (0-based)")
    fig.savefig(OUT / "resolution_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")
    for axis, size in zip(axes, (392, 518, 714)):
        axis.plot(ids, [r[f"{size}_ball_residual_m"] for r in rows], ".-", color="#d55e00", label="shuttle point")
        axis.plot(ids, [r[f"{size}_control_residual_m"] for r in rows], ".-", color="#0072b2", label="no-shuttle control")
        axis.axhline(0, color="black", linewidth=0.6)
        axis.axvspan(199.5, 217.5, color="#93c572", alpha=0.12)
        axis.set_title(f"{size}_clip")
        axis.set_ylabel("local residual (m)")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[-1].set_xlabel("Original video frame (0-based)")
    fig.savefig(OUT / "ball_vs_control_residuals.png", dpi=160)
    plt.close(fig)

    def residual_patch(depth, x, y):
        patch = depth[y - 12:y + 13, x - 12:x + 13].astype(np.float64)
        yy, xx = np.mgrid[-12:13, -12:13]
        radius = np.hypot(xx, yy)
        basis = np.stack([np.ones_like(xx), xx, yy, xx**2, xx*yy, yy**2], axis=-1)
        ring = (radius >= 5) & (radius <= 9)
        coef = np.linalg.lstsq(basis[ring], patch[ring], rcond=None)[0]
        return patch - basis @ coef

    samples = (200, 204, 208, 212, 216)
    fig, axes = plt.subplots(len(samples), 5, figsize=(15, 15), layout="constrained")
    for row_index, frame in enumerate(samples):
        slot = frame - 187
        x, y = map(int, xy[slot])
        control_x, control_y = controls[frame]
        rgb_patch = rgb[slot, y - 12:y + 13, x - 12:x + 13]
        axes[row_index, 0].imshow(rgb_patch, interpolation="nearest")
        axes[row_index, 0].plot(12, 12, "r+", markersize=8)
        axes[row_index, 0].set_title(f"f{frame}: RGB at shuttle")
        patches = [residual_patch(groups[size][slot], x, y) for size in (392, 518, 714)]
        patches.append(residual_patch(groups[714][slot], control_x, control_y))
        limit = max(0.01, float(np.percentile(np.abs(np.stack(patches)), 98)))
        for col, (label, patch) in enumerate(zip(("392 ball", "518 ball", "714 ball", "714 no-ball"), patches), 1):
            image = axes[row_index, col].imshow(patch, cmap="coolwarm", vmin=-limit, vmax=limit)
            axes[row_index, col].plot(12, 12, "k+", markersize=8)
            axes[row_index, col].set_title(f"{label}: {patch[12, 12]:+.3f} m")
            fig.colorbar(image, ax=axes[row_index, col], shrink=0.55, label="m")
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("Raw VDA depth minus local quadratic background; each row uses one color scale")
    fig.savefig(OUT / "keyframe_residual_maps.png", dpi=160)
    plt.close(fig)

    print(json.dumps(result["subsets"]["clear18"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
