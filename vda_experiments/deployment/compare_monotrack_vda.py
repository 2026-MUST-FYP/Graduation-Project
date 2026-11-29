"""Read existing MonoTrack/VDA outputs and audit a conditional camera-depth comparison."""
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RALLY = ROOT / "data/real_rally_001"
OUT = ROOT / "outputs/monotrack_vda_comparison_20261016"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 140})


def csvrows(name):
    with (RALLY / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nullable(s):
    return float(s) if s not in ("", None) else float("nan")


def court_projection():
    """Reproduce Court3D's six-point 11-variable DLT without importing/re-running MonoTrack."""
    pts = np.array([[float(v) for v in line.split(";")] for line in (RALLY / "court.out").read_text().splitlines()])
    assert pts.shape == (6, 2)
    image = pts[[1, 2, 0, 3, 4, 5]]
    world = np.array([[0, 0, 0], [6.1, 0, 0], [0, 13.4, 0], [6.1, 13.4, 0],
                      [0, 6.7, 1.55], [6.1, 6.7, 1.55]], dtype=float)
    a = np.zeros((12, 11)); y = np.zeros(12)
    for i in range(6):
        for j in range(2):
            st = 4 if j else 0
            a[2*i+j, st:st+3] = world[i]
            a[2*i+j, st+3] = 1
            a[2*i+j, -3:] = -image[i, j] * world[i]
            y[2*i+j] = image[i, j]
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    p = np.zeros((3, 4))
    for i in range(3):
        for j in range(4):
            p[i, j] = 1 if (i, j) == (2, 3) else coef[4*i+j]
    return p, pts


def decompose_camera(p):
    # RQ via a QR of the reversed matrix. Choose a proper R and positive visible Z.
    m = p[:, :3]
    j = np.fliplr(np.eye(3))
    q, u = np.linalg.qr(m.T @ j)
    k, rot = j @ u.T @ j, j @ q.T
    d = np.diag([-1.0, 1.0, 1.0])  # positive fx, signed fy: image-y convention
    k, rot = k @ d, d @ rot
    if np.linalg.det(rot) < 0:
        # QR implementations can choose other signs; flip two axes without changing P.
        d2 = np.diag([-1.0, -1.0, 1.0])
        k, rot = k @ d2, d2 @ rot
    assert np.linalg.det(rot) > 0 and np.allclose(rot @ rot.T, np.eye(3), atol=1e-10)
    assert np.allclose(k @ rot, m, atol=1e-9)
    t = np.linalg.solve(k, p[:, 3])
    center = -rot.T @ t
    return k, rot, t, center


def pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def trend(rows, variant, quality=False):
    pairs = []
    for a, b in zip(rows[:-1], rows[1:]):
        if a["frame"] + 1 != b["frame"] or a["shot_index"] != b["shot_index"]:
            continue
        if not all(x["visible"] and x[f"{variant}_depth_valid"] and np.isfinite(x["vda_depth_m"])
                   and (not quality or x[f"{variant}_quality"] == "reprojection_le_20px_in_court") for x in (a, b)):
            continue
        pairs.append((b[f"{variant}_camera_z_m"]-a[f"{variant}_camera_z_m"], b["vda_depth_m"]-a["vda_depth_m"]))
    if not pairs:
        return {"consecutive_same_shot_pairs": 0}
    v = np.array(pairs)
    return {"consecutive_same_shot_pairs": len(v), "delta_pearson": pearson(v[:, 0], v[:, 1]),
            "same_direction_fraction": float(np.mean(np.sign(v[:, 0]) == np.sign(v[:, 1]))),
            "median_abs_monotrack_step_m": float(np.median(abs(v[:, 0]))),
            "median_abs_vda_step_m": float(np.median(abs(v[:, 1])))}


def main():
    p, pts = court_projection()
    k, rot, t, center = decompose_camera(p)
    norm = np.linalg.norm(p[2, :3])
    frames = np.arange(517)
    track = csvrows("trajectory.csv")
    hits = csvrows("hits.csv")
    assert len(track) == len(hits) == 517
    assert np.array_equal([int(r["Frame"]) for r in track], frames)
    assert np.array_equal([int(r["frame"]) for r in hits], frames)
    assert np.allclose([float(r["Time"]) for r in track], frames / 30, atol=1e-8)
    fps = float((RALLY / "fps.txt").read_text().strip())
    cap = cv2.VideoCapture(str(RALLY / "video.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 517
    assert abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 1e-5
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (1280, 720)
    cap.release()

    tracks = {}
    reproj = {}
    projection_max_error = {}
    for variant in ("baseline_aligned", "time_aligned"):
        tr = csvrows(f"reconstructed_3d_{variant}.csv")
        rp = csvrows(f"reprojection_{variant}.csv")
        assert len(tr) == len(rp) == 424
        assert [int(r["frame"]) for r in tr] == list(range(29, 453))
        assert [int(r["frame"]) for r in rp] == list(range(29, 453))
        tracks[variant] = {int(r["frame"]): r for r in tr}
        reproj[variant] = {int(r["frame"]): r for r in rp}
        diffs = []
        for a, b in zip(tr, rp):
            xyz = np.array([float(a[c]) for c in "XYZ"])
            q = p @ np.r_[xyz, 1.]
            uv = q[:2] / q[2]
            saved = np.array([float(b[c]) for c in ("reprojected_X", "reprojected_Y")])
            diffs.append(np.linalg.norm(uv - saved))
        projection_max_error[variant] = float(max(diffs))
        assert projection_max_error[variant] < 1e-6

    all_rows = []
    key = [92,112,186,204,224,242,322,338,373,399]
    key_patches = {}
    with np.load(ROOT / "outputs/real_rally_001/depths.npz", allow_pickle=False) as data:
        depths = data["depths"]
        assert depths.shape == (517, 720, 1280)
        assert np.array_equal(data["frame_indices"], frames)
        assert float(data["fps"]) == fps
        assert np.allclose(data["timestamps_seconds"], frames/fps)
        for f in frames:
            tr = track[f]
            visible = int(tr["Visibility"]) > 0
            x, y = int(float(tr["X"])), int(float(tr["Y"]))
            sample = visible and 0 <= x < 1280 and 0 <= y < 720
            if f in key and sample:
                x0,x1=max(0,x-48),min(1280,x+49);y0,y1=max(0,y-48),min(720,y+49)
                key_patches[int(f)] = depths[f,y0:y1,x0:x1].copy()
            row = {"frame": int(f), "time_s": f/fps, "visible": visible, "x_px": x, "y_px": y,
                   "hit_player": int(hits[f]["hit"]), "shot_index": None,
                   "vda_depth_m": float(depths[f, y, x]) if sample else float("nan")}
            for variant in tracks:
                info = tracks[variant].get(int(f))
                z, rerr = float("nan"), float("nan")
                valid = False
                if info:
                    xyz = np.array([float(info[c]) for c in "XYZ"])
                    z = float((p[2, :3] @ xyz + p[2, 3]) / norm)
                    rerr = nullable(reproj[variant][int(f)]["reprojection_error_px"])
                    valid = bool(np.isfinite(z) and z > 0 and np.isfinite(xyz).all() and np.all(xyz != -1))
                    row["shot_index"] = int(info["shot_index"])
                    row.update({f"{variant}_{c}_m": float(xyz[i]) for i, c in enumerate("XYZ")})
                else:
                    row.update({f"{variant}_{c}_m": float("nan") for c in "XYZ"})
                in_court = bool(info and 0 <= row[f"{variant}_X_m"] <= 6.1 and
                                0 <= row[f"{variant}_Y_m"] <= 13.4 and row[f"{variant}_Z_m"] >= 0)
                quality = "reprojection_le_20px_in_court" if valid and in_court and np.isfinite(rerr) and rerr <= 20 and sample else "excluded"
                row.update({f"{variant}_camera_z_m": z, f"{variant}_minus_vda_m": z-row["vda_depth_m"] if sample and valid else float("nan"),
                            f"{variant}_reprojection_px": rerr, f"{variant}_depth_valid": valid,
                            f"{variant}_in_court": in_court, f"{variant}_quality": quality})
            all_rows.append(row)
    del depths

    with (OUT / "frame_depth_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0])); writer.writeheader()
        for row in all_rows:
            writer.writerow({k: ("" if v is None or isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()})

    summary = {"frame_alignment": "video/2D/hits/VDA IDs 0..516 at 30 fps; reconstructed rows have explicit frames 29..452",
               "camera": {"court_points_xy": pts.tolist(), "projection_P": p.tolist(), "intrinsic_like_K": (k/k[2, 2]).tolist(),
                          "proper_rotation_R": rot.tolist(), "translation_t_m": t.tolist(), "camera_center_world_m": center.tolist(),
                          "depth_formula": "(P[2,:3] dot [X,Y,Z] + P[2,3]) / norm(P[2,:3])",
                          "projection_reproduction_max_px": projection_max_error,
                          "note": "K/R/t are a mathematical factorization of an uncalibrated 6-point DLT, not independently measured camera parameters; fy sign follows image-y convention."},
               "variants": {}, "occlusion_frames": [r["frame"] for r in all_rows if not r["visible"]],
               "real_hit_frames": [r["frame"] for r in all_rows if r["hit_player"] > 0]}
    for variant in tracks:
        both = [r for r in all_rows if r["visible"] and r[f"{variant}_depth_valid"] and np.isfinite(r["vda_depth_m"])]
        good = [r for r in both if r[f"{variant}_quality"] == "reprojection_le_20px_in_court"]
        def metrics(items):
            if not items:
                return {"n": 0}
            a = np.array([r[f"{variant}_camera_z_m"] for r in items]); b = np.array([r["vda_depth_m"] for r in items]); d = a-b
            return {"n": len(items), "pearson_level": pearson(a, b), "median_monotrack_z_m": float(np.median(a)),
                    "median_vda_m": float(np.median(b)), "median_signed_difference_m": float(np.median(d)),
                    "median_absolute_difference_m": float(np.median(abs(d))), "p90_absolute_difference_m": float(np.percentile(abs(d), 90))}
        rr = np.array([r[f"{variant}_reprojection_px"] for r in all_rows]); rr = rr[np.isfinite(rr)]
        summary["variants"][variant] = {"all_visible_valid": metrics(both), "quality_subset": metrics(good),
                                        "reprojection_finite_count": len(rr), "reprojection_median_px": float(np.median(rr)),
                                        "reprojection_p90_px": float(np.percentile(rr, 90)),
                                        "same_shot_trend_all": trend(all_rows, variant), "same_shot_trend_quality": trend(all_rows, variant, True)}

    jump = {int(r["hit_frame"]): nullable(r["boundary_step_m"]) for r in csvrows("3d_hit_boundary_jumps_baseline_aligned.csv")}
    shot_diag = {int(r["shot_index"]): r for r in csvrows("shot_diagnostics_baseline_aligned.csv")}
    real_hits = summary["real_hit_frames"]
    shot_rows = []
    for i,(start,end) in enumerate(zip(real_hits[:-1],real_hits[1:])):
        part=all_rows[start:end]
        row={"shot_index":i,"start_frame":start,"end_frame_exclusive":end,"hit_player":all_rows[start]["hit_player"],
             "visible_frames":sum(x["visible"] for x in part),"occluded_frames":sum(not x["visible"] for x in part),
             "start_boundary_jump_m":jump.get(start,float("nan")),
             "court_boundary_violation_baseline":shot_diag[i]["court_boundary_violation"]=="True"}
        for variant in tracks:
            good=[x for x in part if x[f"{variant}_quality"]=="reprojection_le_20px_in_court"]
            paired=[x for x in part if x["visible"] and x[f"{variant}_depth_valid"] and np.isfinite(x["vda_depth_m"])]
            rep=[x[f"{variant}_reprojection_px"] for x in part if np.isfinite(x[f"{variant}_reprojection_px"])]
            row.update({f"{variant}_valid_paired_count":len(paired),f"{variant}_quality_count":len(good),
                        f"{variant}_median_reprojection_px":float(np.median(rep)) if rep else float("nan"),
                        f"{variant}_median_abs_difference_m":float(np.median([abs(x[f"{variant}_minus_vda_m"]) for x in paired])) if paired else float("nan"),
                        f"{variant}_same_direction_fraction":trend(part,variant).get("same_direction_fraction",float("nan"))})
        row["anomaly_flag"] = bool(row["court_boundary_violation_baseline"] or
                                   np.isfinite(row["start_boundary_jump_m"]) and row["start_boundary_jump_m"]>1 or
                                   row["baseline_aligned_median_reprojection_px"]>30)
        shot_rows.append(row)
    with (OUT/"shot_summary.csv").open("w",encoding="utf-8-sig",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(shot_rows[0]));writer.writeheader();writer.writerows(shot_rows)
    summary["shot_anomaly_rule"]="Baseline court-boundary violation OR start boundary jump >1 m OR median reprojection >30 px; descriptive flags, not ground truth"
    summary["flagged_shots"]=[{"shot_index":r["shot_index"],"start_frame":r["start_frame"],"end_frame_exclusive":r["end_frame_exclusive"]} for r in shot_rows if r["anomaly_flag"]]

    # Reuse the earlier 32-frame VDA experiment only as a temporal-context sensitivity check.
    clip_rows=[]
    for size in (392,518):
        with np.load(ROOT/f"outputs/shuttle_diagnostic_20261016/depths_{size}_clip32.npz",allow_pickle=False) as clip:
            ids=clip["frame_indices"];data=clip["depths"]
            assert np.array_equal(ids,np.arange(187,219)) and data.shape==(32,720,1280)
            for i,ff in enumerate(ids):
                r=all_rows[int(ff)];val=float(data[i,r["y_px"],r["x_px"]])
                clip_rows.append({"frame":int(ff),"input_size":size,"vda_clip_depth_m":val,
                                  "baseline_monotrack_camera_z_m":r["baseline_aligned_camera_z_m"],
                                  "mono_minus_clip_vda_m":r["baseline_aligned_camera_z_m"]-val,
                                  "baseline_reprojection_px":r["baseline_aligned_reprojection_px"],
                                  "baseline_quality":r["baseline_aligned_quality"]})
    with (OUT/"clip_392_518_sensitivity.csv").open("w",encoding="utf-8-sig",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(clip_rows[0]));writer.writeheader();writer.writerows(clip_rows)
    summary["clip_392_518_sensitivity"]={}
    for size in (392,518):
        subset=[r for r in clip_rows if r["input_size"]==size]
        good=[r for r in subset if r["baseline_quality"]=="reprojection_le_20px_in_court"]
        summary["clip_392_518_sensitivity"][str(size)]={"frames":len(subset),"quality_frames":len(good),
            "median_abs_difference_all_m":float(np.median([abs(r["mono_minus_clip_vda_m"]) for r in subset])),
            "median_abs_difference_quality_m":float(np.median([abs(r["mono_minus_clip_vda_m"]) for r in good])) if good else None}

    f = np.array([r["frame"] for r in all_rows]); vda = np.array([r["vda_depth_m"] for r in all_rows]);
    hits_f = summary["real_hit_frames"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True, layout="constrained")
    axes[0].plot(f, vda, color="#2874aa", lw=1, label="VDA at visible 2D point")
    colors = {"baseline_aligned": "#dc7b20", "time_aligned": "#248d65"}
    for variant in tracks:
        zz = np.array([r[f"{variant}_camera_z_m"] if r[f"{variant}_depth_valid"] else np.nan for r in all_rows])
        axes[0].plot(f, zz, color=colors[variant], lw=1, alpha=.85, label=f"MonoTrack {variant}")
        qq = np.array([r[f"{variant}_quality"] == "reprojection_le_20px_in_court" for r in all_rows])
        axes[0].scatter(f[qq], zz[qq], s=4, color=colors[variant], alpha=.75)
    for ax in axes:
        for h in hits_f: ax.axvline(h, color="#b06bb5", lw=.55, alpha=.45)
        for a,b in [(92,98),(335,353)]:ax.axvspan(a,b,color="#9e9e9e",alpha=.17)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Estimated camera-axis depth (m)"); axes[0].set_title("Existing predictions on original video frames; vertical lines = hits, gray = occlusion")
    axes[0].legend(ncol=3, fontsize=8)
    for variant in tracks:
        d = np.array([r[f"{variant}_minus_vda_m"] for r in all_rows])
        axes[1].plot(f, d, color=colors[variant], lw=1, label=f"{variant} minus VDA")
    axes[1].axhline(0,color="black",lw=.7);axes[1].set_ylabel("Depth difference (m)");axes[1].set_xlabel("Original video frame (0 based)")
    axes[1].legend(fontsize=8)
    for h in [112,130,224,242,322,373,399]:axes[1].annotate(str(h),(h,0),xytext=(0,9),textcoords="offset points",rotation=90,fontsize=7)
    fig.savefig(OUT / "depth_and_difference_curves.png");plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True, layout="constrained")
    for variant in tracks:
        y = np.array([r[f"{variant}_reprojection_px"] for r in all_rows]);axes[0].plot(f,y,color=colors[variant],lw=.8,label=variant)
    axes[0].axhline(20,color="black",ls="--",lw=.8,label="descriptive 20 px filter")
    axes[0].set_ylim(0, min(400,max(50,np.nanpercentile(y,99))));axes[0].set_ylabel("2D reprojection error (px)");axes[0].legend()
    for variant in tracks:
        zz = np.array([r[f"{variant}_camera_z_m"] for r in all_rows]); dd=np.r_[np.nan,np.abs(np.diff(zz))]
        axes[1].plot(f,dd,color=colors[variant],lw=.8,label=variant)
    axes[1].set_ylabel("Absolute frame-to-frame MonoTrack depth step (m)");axes[1].set_xlabel("Frame")
    for ax in axes:
        for h in hits_f:ax.axvline(h,color="#b06bb5",lw=.5,alpha=.55)
        for a,b in [(92,98),(335,353)]:ax.axvspan(a,b,color="#9e9e9e",alpha=.17)
        ax.grid(alpha=.2)
    fig.savefig(OUT / "quality_and_anomalies.png");plt.close(fig)

    cap = cv2.VideoCapture(str(RALLY / "video.mp4"))
    fig, axes = plt.subplots(5, 2, figsize=(11, 14), layout="constrained")
    for ax, ff in zip(axes.flat, key):
        cap.set(cv2.CAP_PROP_POS_FRAMES,ff);ok,bgr=cap.read();assert ok
        img=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);r=all_rows[ff];x,y=r["x_px"],r["y_px"]
        ax.imshow(img)
        if r["visible"]:ax.set_xlim(max(0,x-130),min(1280,x+130));ax.set_ylim(min(720,y+110),max(0,y-110))
        if r["visible"]:ax.plot(x,y,"r+",ms=10,mew=1.6)
        tag=("hit " if r["hit_player"] else "")+("occluded " if not r["visible"] else "")
        b=r["baseline_aligned_camera_z_m"];v=r["vda_depth_m"]
        ax.set_title(f"f{ff} {tag}| Mono Z {b:.2f} m | VDA {v:.2f} m",fontsize=8)
        ax.axis("off")
    cap.release();fig.suptitle("Original RGB key frames; red cross = visible 2D coordinate (no cross for occlusion)")
    fig.savefig(OUT / "keyframe_rgb_comparison.png");plt.close(fig)

    fig,axes=plt.subplots(4,2,figsize=(10,12),layout="constrained")
    for rownum,ff in enumerate([112,204,224,373]):
        cap=cv2.VideoCapture(str(RALLY/"video.mp4"));cap.set(cv2.CAP_PROP_POS_FRAMES,ff);ok,bgr=cap.read();cap.release();assert ok
        r=all_rows[ff];x,y=r["x_px"],r["y_px"]
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)[max(0,y-48):min(720,y+49),max(0,x-48):min(1280,x+49)]
        depth=key_patches[ff]
        axes[rownum,0].imshow(rgb);axes[rownum,0].plot(rgb.shape[1]//2,rgb.shape[0]//2,"r+",ms=7)
        im=axes[rownum,1].imshow(depth,cmap="viridis");axes[rownum,1].plot(depth.shape[1]//2,depth.shape[0]//2,"r+",ms=7)
        fig.colorbar(im,ax=axes[rownum,1],shrink=.7,label="VDA m")
        axes[rownum,0].set_title(f"f{ff} original RGB, 2D point")
        axes[rownum,1].set_title(f"VDA point {r['vda_depth_m']:.2f} m; Mono Z {r['baseline_aligned_camera_z_m']:.2f} m",fontsize=9)
        for ax in axes[rownum]:ax.axis("off")
    fig.suptitle("Key frames: original RGB and VDA raw local depth; MonoTrack camera Z is a single 3D point",fontsize=11)
    fig.savefig(OUT/"keyframe_depth_patches.png");plt.close(fig)

    (OUT / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"variants": summary["variants"],"camera_center":center.tolist(),"K_like":(k/k[2,2]).tolist()},indent=2))


if __name__ == "__main__": main()
