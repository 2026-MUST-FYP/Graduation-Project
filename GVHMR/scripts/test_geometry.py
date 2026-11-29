from pathlib import Path
import subprocess
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');repo='/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python'
with (r/'logs'/'geometry_tests.log').open('w',encoding='utf-8') as f:
 for module in ['tools.demo.test_intrinsics_adapter','tools.demo.test_renderer_intrinsics']:
  f.write('TEST '+module+'\n');f.flush();p=subprocess.run(['wsl','-d','Ubuntu-22.04','--cd',repo,'--',py,'-m',module],stdout=f,stderr=subprocess.STDOUT)
  print(module,p.returncode,flush=True)
  if p.returncode: raise SystemExit(p.returncode)
