from pathlib import Path
import subprocess
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');base='/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python'
with (r/'logs'/'pip_install.log').open('w') as f:
 p=subprocess.run(['wsl','-d','Ubuntu-22.04','--cd',base,'--',py,'-m','pip','install','--no-input','--progress-bar','off','-r','requirements.txt'],stdout=f,stderr=subprocess.STDOUT)
 print('pip requirements exit',p.returncode,flush=True)
 if p.returncode: raise SystemExit(p.returncode)
 p=subprocess.run(['wsl','-d','Ubuntu-22.04','--cd',base,'--',py,'-m','pip','install','--no-input','--no-build-isolation','-e','.'],stdout=f,stderr=subprocess.STDOUT)
 print('editable exit',p.returncode,flush=True)
