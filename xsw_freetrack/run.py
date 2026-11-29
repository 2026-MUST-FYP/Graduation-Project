"""Portable runner for the packaged 517-frame comparison rally."""
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'source'))
from ai_badminton.court import read_court, court_points_to_corners_and_poles
from ai_badminton.pose import Pose, read_player_poses
from ai_badminton.rally_reconstructor import Court3D, RallyReconstructor
from ai_badminton.trajectory import Trajectory
from package_settings import METHOD, TITLE


def calibrated_court():
    corners,poles = court_points_to_corners_and_poles(read_court(str(ROOT/'input/court.out')))
    court = Court3D(corners,poles)
    world = np.array([[.46,0,0],[5.64,0,0],[.46,13.4,0],[5.64,13.4,0],
                      [0,6.7,1.55],[6.1,6.7,1.55]])
    image = np.array(corners+poles)
    A, b = [], []
    for w,uv in zip(world,image):
        for j in range(2):
            row = np.zeros(11)
            row[j*4:j*4+4] = [*w,1]
            row[8:] = -uv[j]*w
            A.append(row)
            b.append(uv[j])
    court.camProj = np.r_[np.linalg.lstsq(A,b,rcond=None)[0],1].reshape(3,4)
    H,_ = cv2.findHomography(world[:4,:2]/[6.1,13.4],image[:4],0)
    court.court2d.H = H
    court.court2d.inv_H = np.linalg.inv(H)
    return court


def project(projection, xyz):
    camera = np.c_[xyz,np.ones(len(xyz))] @ projection.T
    return camera[:,:2]/camera[:,2:]


def reconstruct(court, pred, fps):
    hits = pd.read_csv(ROOT/'input/hits.csv')
    poses = read_player_poses(str(ROOT/'input/rally'))
    assert np.array_equal(pred.Frame,np.arange(len(hits)))
    assert np.array_equal(hits.frame,np.arange(len(hits)))
    events = [(i,int(player)) for i,player in enumerate(hits.hit) if player>0]
    frames = np.array([i for i,_ in events])
    points = pred[['X','Y']].to_numpy(float,copy=True)
    visible = (pred.Visibility.to_numpy()==1) & np.isfinite(points).all(axis=1) & (points!=0).all(axis=1)
    points[~visible] = np.nan
    if METHOD == 'original':
        model = RallyReconstructor(court,poses,Trajectory(str(ROOT/'input/tracknet.csv'),interp=True),hits)
        positions = model.reconstruct(fps,recon_first=False)[frames[0]:frames[-1]]
    else:
        feet = []
        for frame,player in events:
            pose = Pose()
            pose.init_from_kparray(poses[player-1].iloc[frame].tolist())
            feet.append(court.pixel_to_court(pose.get_base())*np.array([6.1,13.4]))
        feet = np.array(feet)
        if METHOD == 'joint':
            from stable_reconstruction import fit_rally
            segments,result = fit_rally(points,frames,feet,court.camProj,fps)
            print(result.message)
        elif METHOD == 'plane':
            from plane_geometry import geometry
            segments = geometry(points,frames,feet,court.camProj,12)
        else:
            raise ValueError(f'Unknown package method {METHOD}')
        positions = np.concatenate([s[:-1] for s in segments])
    return np.arange(frames[0],frames[-1]), positions, points


def render(video, fps, tracks, points):
    source = cv2.VideoCapture(str(video))
    if not source.isOpened():
        raise OSError(f'Cannot open {video}')
    size = (int(source.get(3)),int(source.get(4)))
    path = ROOT/'羽毛球轨迹标记.mp4'
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
    frame = 0
    marks = 0
    try:
        if not writer.isOpened():
            raise OSError(f'Cannot create {path}')
        while True:
            ok,image = source.read()
            if not ok:
                break
            uv = tracks.get(frame)
            status = 'Outside reconstructed flight segments'
            if uv is not None:
                status = 'No reconstruction'
                if np.isfinite(uv).all():
                    u,v = np.rint(uv).astype(int)
                    if 0<=u<size[0] and 0<=v<size[1]:
                        cv2.circle(image,(u,v),11,(15,15,15),5,cv2.LINE_AA)
                        cv2.circle(image,(u,v),11,(0,225,255),2,cv2.LINE_AA)
                        status = 'Projected 3D estimate shown'
                        marks += 1
                    else:
                        status = 'Projected position outside frame'
            if np.isfinite(points[frame]).all():
                u,v = np.rint(points[frame]).astype(int)
                cv2.circle(image,(u,v),3,(10,10,10),-1,cv2.LINE_AA)
                cv2.circle(image,(u,v),2,(255,255,255),-1,cv2.LINE_AA)
            cv2.rectangle(image,(10,10),(610,96),(30,30,30),-1)
            for i,line in enumerate([f'{TITLE} | frame {frame}',status,
                                     'Yellow ring: projected estimate | White dot: TrackNet']):
                cv2.putText(image,line,(22,34+24*i),cv2.FONT_HERSHEY_SIMPLEX,.6,
                            (255,255,255),1,cv2.LINE_AA)
            writer.write(image)
            frame += 1
    finally:
        source.release()
        writer.release()
    check = cv2.VideoCapture(str(path))
    decoded = 0
    while check.read()[0]:
        decoded += 1
    check.release()
    assert decoded == frame == len(points) and marks > 0
    print(f'{TITLE}: {decoded} decoded frames, {marks} visible rings')


def main():
    court = calibrated_court()
    fps = float((ROOT/'input/fps.txt').read_text())
    pred = pd.read_csv(ROOT/'input/tracknet.csv')
    frames, xyz, points = reconstruct(court,pred,fps)
    uv = project(court.camProj,xyz)
    pd.DataFrame(dict(frame=frames,X=xyz[:,0],Y=xyz[:,1],Z=xyz[:,2],
                      u=uv[:,0],v=uv[:,1])).to_csv(ROOT/'轨迹坐标.csv',index=False)
    if not (ROOT/'input/video.mp4').is_file():
        print('Coordinates saved. Supply input/video.mp4 to render the overlay.')
        return
    render(ROOT/'input/video.mp4',fps,dict(zip(frames,uv)),points)


if __name__ == '__main__':
    main()
