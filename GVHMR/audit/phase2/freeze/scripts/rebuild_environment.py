from pathlib import Path
import subprocess
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');conda='/home/zp/gvhmr-conda/bin/conda';repo='/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR'
commands=[['wsl','-d','Ubuntu-22.04','--',conda,'env','remove','-n','gvhmr','-y'],['wsl','-d','Ubuntu-22.04','--',conda,'create','-y','-n','gvhmr','python=3.10','pip','setuptools=69.5.1','gxx_linux-64','ffmpeg']]
base=['wsl','-d','Ubuntu-22.04','--cd',repo,'--',conda,'run','--no-capture-output','-n','gvhmr','python','-m','pip']
commands += [base+['install','--no-input','--progress-bar','off','numpy==1.23.5','setuptools==69.5.1','wheel','cython'],base+['install','--no-input','--progress-bar','off','--no-build-isolation','-r','requirements.txt','pytorch-lightning==2.3.0'],base+['install','--no-build-isolation','-e','.']]
with (r/'logs'/'environment_rebuild_D_drive.log').open('w',encoding='utf-8') as log:
 for i,cmd in enumerate(commands):
  print('START step',i,flush=True);log.write('COMMAND '+repr(cmd)+'\n');log.flush()
  p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
  print('END step',i,p.returncode,flush=True)
  if p.returncode: raise SystemExit(p.returncode)
