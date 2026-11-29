"""Render pose, annotated strike timing, and shuttle reconstruction for each method."""
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import Pose, calibrated_court
from render_three_way_3d import METHODS, PACKAGES, OUTPUT


ROOT = Path(__file__).resolve().parent
POSES = ROOT / 'pose'
NAME = '球员姿态与击球轨迹演示.mp4'
PLAYER_COLORS = ((100, 235, 70), (245, 190, 55))
BALL = (35, 235, 255)
LIGHT = (234, 238, 243)
MUTED = (166, 183, 201)
DARK = (13, 23, 35)
WIDTH, HEIGHT = 1744, 800


def text(image, words, xy, scale=.63, color=LIGHT, thickness=1):
    cv2.putText(image, words, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def visible(point, width=1280, height=720):
    return np.isfinite(point).all() and 0 <= point[0] < width and 0 <= point[1] < height


def pixel(point):
    return tuple(np.rint(point).astype(int))


def read_pose(side, frame_ids):
    path = POSES / f'rally_player_{side}_before_interpolation.csv'
    table = pd.read_csv(path)
    assert np.array_equal(table.frame,frame_ids), path
    names = [f'{joint}_{axis}' for joint in Pose.joint_names for axis in ('x','y')]
    return table[names].to_numpy().reshape(len(frame_ids),17,2)


def draw_player(image, pose, index):
    color = PLAYER_COLORS[index]
    available = np.array([visible(p) and np.any(p != 0) for p in pose])
    for i, j in Pose.skeleton:
        if available[i] and available[j]:
            cv2.line(image,pixel(pose[i]),pixel(pose[j]),DARK,4,cv2.LINE_AA)
            cv2.line(image,pixel(pose[i]),pixel(pose[j]),color,2,cv2.LINE_AA)
    for p in pose[available]:
        cv2.circle(image,pixel(p),3,DARK,-1,cv2.LINE_AA)
        cv2.circle(image,pixel(p),2,color,-1,cv2.LINE_AA)
    ankles = pose[15:17][available[15:17]]
    if len(ankles)==0:
        return None
    center = ankles.mean(axis=0)
    x, y = pixel(center)
    cv2.drawMarker(image,(x,y),DARK,cv2.MARKER_CROSS,20,5,cv2.LINE_AA)
    cv2.drawMarker(image,(x,y),color,cv2.MARKER_CROSS,17,2,cv2.LINE_AA)
    if available.any():
        top = np.min(pose[available,1])
        anchor = (int(np.clip(x-20,0,1238)),int(np.clip(top-10,24,706)))
        text(image,f'P{index+1}',anchor,.68,DARK,4)
        text(image,f'P{index+1}',anchor,.68,color,2)
    return center


def draw_ball(image, rows, frame, latest_hit, observation):
    point = rows[frame,:2]
    if visible(observation):
        cv2.circle(image,pixel(observation),4,DARK,-1,cv2.LINE_AA)
        cv2.circle(image,pixel(observation),3,LIGHT,-1,cv2.LINE_AA)
    if not visible(point):
        return 'Outside image' if np.isfinite(point).all() else 'No 3D estimate'
    trail = rows[max(0, latest_hit, frame-9):frame+1,:2]
    for a,b in zip(trail[:-1],trail[1:]):
        if visible(a) and visible(b):
            cv2.line(image,pixel(a),pixel(b),DARK,4,cv2.LINE_AA)
            cv2.line(image,pixel(a),pixel(b),BALL,2,cv2.LINE_AA)
    cv2.circle(image,pixel(point),11,DARK,5,cv2.LINE_AA)
    cv2.circle(image,pixel(point),11,BALL,2,cv2.LINE_AA)
    return '3D estimate projected'


def event_caption(index, hit_frames, hitter_ids, fps):
    frame = int(hit_frames[index])
    return f'{frame/fps:.2f} s   |   frame {frame:03d}   |   P{hitter_ids[index]}'


def draw_sidebar(canvas, title, frame, fps, hit_frames, hitter_ids, anchors, court, row, status):
    x = 1308
    text(canvas,title,(x,46),.8,thickness=2)
    text(canvas,f'{frame/fps:05.2f} s   /   Frame {frame:03d}',(x,85),.75)
    cv2.line(canvas,(x,108),(1713,108),MUTED,1)
    latest = np.searchsorted(hit_frames,frame,side='right')-1
    on_hit = latest>=0 and hit_frames[latest]==frame
    text(canvas,'Annotated strike' if on_hit else 'Last annotated strike',(x,144),.65,
         BALL if on_hit else MUTED,2 if on_hit else 1)
    text(canvas,event_caption(latest,hit_frames,hitter_ids,fps) if latest>=0 else 'None yet',(x,176),.66)
    text(canvas,'Next annotated strike',(x,217),.65,MUTED)
    text(canvas,event_caption(latest+1,hit_frames,hitter_ids,fps) if latest+1<len(hit_frames) else 'None',
         (x,249),.66)
    text(canvas,'Player feet  /  court coordinates',(x,299),.63,MUTED)
    for i,point in enumerate(anchors):
        value = 'unavailable'
        if point is not None:
            xy = court.pixel_to_court(point)*[6.1,13.4]
            if np.isfinite(xy).all():
                value = f'x {xy[0]:5.2f} m    y {xy[1]:5.2f} m'
        text(canvas,f'P{i+1}   {value}',(x,332+32*i),.66,PLAYER_COLORS[i])
    text(canvas,'Shuttle  /  reconstructed position',(x,428),.63,MUTED)
    text(canvas,status,(x,461),.67,BALL)
    if np.isfinite(row[2:]).all():
        text(canvas,f'X {row[2]:.2f}   Y {row[3]:.2f}   Z {row[4]:.2f} m',(x,494),.65)
    for i, line in enumerate([
        'Skeletons: saved HRNet estimates',
        'Crosses: ankles projected to the court',
        'Strike times: existing manual annotations',
        'Yellow: reprojected ball and recent trail',
        'White dot: TrackNet observation',
    ]):
        text(canvas,line,(x,553+28*i),.56,MUTED)


def draw_timeline(canvas, frame, count, hit_frames, hitter_ids):
    left, right, y = 30, 1715, 764
    span = (right-left)/(count-1)
    cv2.line(canvas,(left,y),(right,y),MUTED,1)
    text(canvas,'Rally timeline  /  dots mark annotated strikes',(left,744),.52,MUTED)
    for h,player in zip(hit_frames,hitter_ids):
        x = round(left+h*span)
        cv2.circle(canvas,(x,y),4,PLAYER_COLORS[player-1],-1,cv2.LINE_AA)
    x = round(left+frame*span)
    cv2.line(canvas,(x,y-9),(x,y+10),BALL,2,cv2.LINE_AA)


def main():
    first = ROOT.parent / 'input'
    hits = pd.read_csv(first/'hits.csv')
    frames = np.arange(len(hits))
    assert np.array_equal(hits.frame,frames)
    events = hits[hits.hit>0]
    hit_frames, hitter_ids = events.frame.to_numpy(), events.hit.to_numpy()
    assert np.isin(hitter_ids,[1,2]).all()
    fps = float((first/'fps.txt').read_text())
    court = calibrated_court()
    poses = np.stack([read_pose(side,frames) for side in ('bottom','top')])
    observation = pd.read_csv(first/'tracknet.csv')
    assert np.array_equal(observation.Frame,frames)
    uv = observation[['X','Y']].to_numpy(float,copy=True)
    uv[observation.Visibility.to_numpy()!=1] = np.nan
    tracks = []
    for folder, _, _ in METHODS:
        table = pd.read_csv(PACKAGES/folder/'轨迹坐标.csv')
        assert np.array_equal(table.frame,np.arange(hit_frames[0],hit_frames[-1]))
        rows = np.full((len(frames),5),np.nan)
        rows[table.frame] = table[['u','v','X','Y','Z']].to_numpy()
        tracks.append(rows)
    paths = [PACKAGES/folder/NAME for folder,_,_ in METHODS]
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(first/'video.mp4'))
        stack.callback(cap.release)
        if not cap.isOpened() or (cap.get(3),cap.get(4))!=(1280,720):
            raise OSError('Expected 1280x720 source video')
        writers = []
        for path in paths:
            writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(WIDTH,HEIGHT))
            stack.callback(writer.release)
            if not writer.isOpened():
                raise OSError(f'Cannot open {path}')
            writers.append(writer)
        for frame in frames:
            success, original = cap.read()
            if not success:
                raise OSError(f'Missing source frame {frame}')
            anchors = [draw_player(original,poses[i,frame],i) for i in range(2)]
            previous = np.searchsorted(hit_frames,frame,side='right')-1
            shot_start = int(hit_frames[previous]) if previous>=0 else 0
            for i,((_,title,_),rows,writer) in enumerate(zip(METHODS,tracks,writers)):
                canvas = np.empty((HEIGHT,WIDTH,3),np.uint8)
                canvas[:]=DARK
                screen = canvas[:720,:1280]
                screen[:] = original
                status = draw_ball(screen,rows,frame,shot_start,uv[frame])
                if frame<hit_frames[0] or frame>=hit_frames[-1]:
                    status = 'Outside reconstructed interval'
                draw_sidebar(canvas,title,frame,fps,hit_frames,hitter_ids,anchors,court,rows[frame],status)
                draw_timeline(canvas,frame,len(frames),hit_frames,hitter_ids)
                writer.write(canvas)
                if frame==130 and i==1:
                    cv2.imencode('.png',canvas)[1].tofile(str(OUTPUT/'姿态击球轨迹演示预览.png'))
        assert not cap.grab(), 'Unexpected extra source frame'
    for path in paths:
        cap=cv2.VideoCapture(str(path))
        assert cap.isOpened() and np.isclose(cap.get(cv2.CAP_PROP_FPS),fps)
        count=0
        while cap.read()[0]:
            count+=1
        cap.release()
        assert count==len(frames)
    counts=[int(np.isfinite(track[:,2:]).all(axis=1).sum()) for track in tracks]
    print(f'Verified {len(paths)} videos, {len(frames)} frames each, {fps:g} fps, {len(hit_frames)} strikes, reconstruction coverage {counts}.')


if __name__=='__main__':
    main()
