# MonoTrack joint flight fitting

Builds on Peng Zhang’s zp_monotrack reproduction. The joint fit masks missing detections, uses a robust reprojection loss and couples the position of adjacent flights at each hit.

From this directory, install the dependencies with `python -m pip install -r requirements.txt` and run `python run.py`. The included saved TrackNet points and court, feet and hit annotations reconstruct the 517-frame comparison rally without downloading footage. Output is `轨迹坐标.csv` with frame, X, Y, Z (court metres) and u, v (image pixels). Missing estimates are blank. The final hit is the end boundary; the exported interval is frames 29–452 inclusive.

The matching 1280×720, 30 fps clip is `monotrack_3d_reproduction/data/TrackNetV2/real_rally_input_001/video.mp4` on the team’s zp_monotrack branch. Place a local copy at `input/video.mp4` to render the annotated video. New rallies require their own aligned inputs. The reference CSV is the saved experimental output. Independent 3D ground truth is unavailable.

Shared MonoTrack code comes from https://github.com/jhwang7628/monotrack. See `source/MonoTrack-LICENSE` for the Adobe research license.

With the matching input video, run `python replay/render_three_way_3d.py` or `python replay/render_player_pose_demos.py` to render the saved three-method comparison and pose/hit overlays. The three saved tracks refer to the same clip. The pose overlay uses saved HRNet estimates and manually annotated hit times.
