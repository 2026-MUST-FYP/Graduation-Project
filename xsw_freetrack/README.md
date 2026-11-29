# FreeTrack flight-plane comparison

Local implementation of the flight-plane construction in https://doi.org/10.1007/s00138-026-01929-3. Estimated court anchors define a plane for each flight. Viewing rays intersect that plane. The runner fills gaps up to 12 frames. This is the geometry comparison, not the authors’ full tracker.

From this directory, install the dependencies with `python -m pip install -r requirements.txt` and run `python run.py`. The included saved TrackNet points and court, feet and hit annotations reconstruct the 517-frame comparison rally without downloading footage. Output is `轨迹坐标.csv` with frame, X, Y, Z (court metres) and u, v (image pixels). Missing estimates are blank. The final hit is the end boundary; the exported interval is frames 29–452 inclusive.

The matching 1280×720, 30 fps clip is `monotrack_3d_reproduction/data/TrackNetV2/real_rally_input_001/video.mp4` on the team’s zp_monotrack branch. Place a local copy at `input/video.mp4` to render the annotated video. New rallies require their own aligned inputs. The reference CSV is the saved experimental output. Independent 3D ground truth is unavailable.

Shared MonoTrack code comes from https://github.com/jhwang7628/monotrack. See `source/MonoTrack-LICENSE` for the Adobe research license.
