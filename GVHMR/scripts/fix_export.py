from pathlib import Path
p=Path(r'D:\毕设\调研阶段\splm\GVHMR\GVHMR\tools\demo\staged_badminton.py');s=p.read_text(encoding='utf-8-sig').replace('model.v_template.shape[0]','model.bm.v_template.shape[0]')
s=s.replace("    color=[.9,.35,.15]", "    calibration=json.loads((folder/'intrinsics_used.json').read_text())\n    status='CALIBRATED_INPUT_K' if calibration['calibrated_experiment'] else 'NON_CALIBRATED'\n    color=[.9,.35,.15]")
s=s.replace("{args.player} SMPL-X | NON_CALIBRATED | frame", "{args.player} SMPL-X | {status} | frame")
p.write_text(s,encoding='utf-8')
