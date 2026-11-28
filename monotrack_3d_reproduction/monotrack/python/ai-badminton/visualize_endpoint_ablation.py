"""Render existing A+End sequential CSV using the original baseline video renderer.
No reconstruction, label edits or baseline overwrites.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from visualize_real_rally_3d import (
    Court3DRenderer, load_xyz_by_frame, draw_left_video_frame, draw_label,
    open_video_writer, unicode_imwrite)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent/'data/TrackNetV2/real_rally_work/real_rally_001'
DEFAULT = ROOT/'diagnostics/real_rally_001_endpoint_observation/20261023_AplusEnd_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_video(path, expected, fps, size):
    cap = cv2.VideoCapture(str(path)); count = 0
    if not cap.isOpened():
        raise RuntimeError('Cannot reopen output '+str(path))
    got_fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert (frame.shape[1], frame.shape[0]) == size
        count += 1
    cap.release()
    assert count == expected and abs(got_fps-fps)<1e-5
    return dict(decoded_frames=count,fps=got_fps,width=size[0],height=size[1],bytes=path.stat().st_size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,default=DEFAULT)
    parser.add_argument('--data',type=Path,default=DATA)
    args=parser.parse_args();out=args.experiment.resolve()
    out.relative_to((ROOT/'diagnostics').resolve())
    recon_path=out/'AplusEnd_sequential_frames.csv'
    files=[recon_path,args.data/'trajectory.csv',args.data/'hits.csv',args.data/'video.mp4']
    before={str(p):digest(p) for p in files}
    recon,xyz=load_xyz_by_frame(recon_path)
    assert np.array_equal(recon.frame,np.arange(29,453)) and len(xyz)==424
    tr=pd.read_csv(args.data/'trajectory.csv');hits=pd.read_csv(args.data/'hits.csv')
    cap=cv2.VideoCapture(str(args.data/'video.mp4'))
    assert cap.isOpened()
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    assert n==len(tr)==len(hits)==517 and abs(fps-30)<1e-6
    combined=out/'visualization_AplusEnd_sequential.mp4'
    only=out/'visualization_3d_only_AplusEnd_sequential.mp4'
    preview=out/'visualization_AplusEnd_preview_frame322.png'
    assert not any(p.exists() for p in [combined,only,preview]), 'Refusing to overwrite visualization'
    renderer=Court3DRenderer(720,720)
    left_width=round(width*720/height)
    writers=[open_video_writer(combined,fps,(left_width+720,720)),open_video_writer(only,fps,(720,720))]
    try:
        for f in range(n):
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError('Unexpected end of source video at '+str(f))
            left=draw_left_video_frame(frame,f,n,tr,hits)
            left=cv2.resize(left,(left_width,720),interpolation=cv2.INTER_AREA)
            right=renderer.render(f,xyz,hit_value=int(hits.iloc[f].hit))
            draw_label(right,'A+End sequential | original timing',(16,700),color=(130,40,100),scale=.48,thickness=1)
            if f in xyz:
                x,y,z=xyz[f]
                if not (0<=x<=6.1 and 0<=y<=13.4 and z>=0):
                    draw_label(right,'OUTSIDE COURT / BELOW GROUND',(16,670),color=(0,0,200),scale=.48,thickness=1)
            joined=np.hstack([left,right])
            writers[0].write(joined);writers[1].write(right)
            if f==322:
                unicode_imwrite(preview,joined)
            if f%50==0:
                print('Rendered {}/{}'.format(f,n-1),flush=True)
    finally:
        cap.release()
        for w in writers:
            w.release()
        plt.close(renderer.fig)
    result={str(combined.name):verify_video(combined,n,fps,(left_width+720,720)),
            str(only.name):verify_video(only,n,fps,(720,720))}
    assert before=={str(p):digest(p) for p in files}
    result.update(input_sha256=before,inputs_unchanged=True,reconstruction_run=False,
        frame_mapping='CSV frame values 29..452; no 3D for 0..28 and 453..516',
        display='Original baseline renderer/view and 20-frame tail; no smoothing; fixed court axes; outside flag')
    (out/'video_render_record.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
