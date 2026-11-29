"""Read back exported artifacts and validate frame correspondence."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np

for directory in map(Path, sys.argv[1:]):
    report = json.loads((directory/'run_metadata.json').read_text(encoding='utf-8'))
    expected = report['depth_shape_thw']
    with np.load(directory/'depths.npz', allow_pickle=False) as z:
        depths = z['depths']
        assert list(depths.shape) == expected
        assert depths.dtype == np.float32
        assert np.isfinite(depths).all()
        assert (depths >= 0).all()
        assert np.array_equal(z['frame_indices'], np.arange(expected[0]))
        assert np.allclose(z['timestamps_seconds'], np.arange(expected[0])/report['output_fps'])
        assert float(z['fps']) == report['output_fps']
        result = {'npz_keys':z.files, 'depth_shape':list(depths.shape),
                  'dtype':str(depths.dtype), 'finite':True,
                  'frame_mapping_verified':True, 'videos':{}}
        del depths
    for filename in ['rgb.mp4','depth.mp4','rgb_depth.mp4']:
        cap = cv2.VideoCapture(str(directory/filename))
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            expected_w = expected[2] * (2 if filename == 'rgb_depth.mp4' else 1)
            assert frame.shape[:2] == (expected[1], expected_w)
            count += 1
        cap.release()
        assert count == expected[0], (filename, count, expected[0])
        result['videos'][filename] = {'decoded_frames':count, 'all_frames_readable':True}
    (directory/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(directory.name, json.dumps(result), flush=True)
