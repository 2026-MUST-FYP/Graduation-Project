from pathlib import Path
import ast
r=Path(r'D:\毕设\调研阶段\splm\GVHMR\GVHMR')
paths=['tools/demo/staged_badminton.py','tools/demo/demo.py','tools/demo/test_intrinsics_adapter.py','hmr4d/utils/geo/intrinsics_io.py','hmr4d/utils/geo/hmr_cam.py','hmr4d/utils/preproc/vitpose.py','hmr4d/utils/preproc/vitfeat_extractor.py']
for p in paths: ast.parse((r/p).read_text(encoding='utf-8-sig'));print('syntax OK',p)
