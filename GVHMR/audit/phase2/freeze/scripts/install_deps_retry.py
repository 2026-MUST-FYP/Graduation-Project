from pathlib import Path
import subprocess
root=Path(r'D:\毕设\调研阶段\splm\GVHMR'); repo='/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR'
base=['wsl','-d','Ubuntu-22.04','--cd',repo,'--','/home/zp/gvhmr-conda/bin/conda','run','--no-capture-output','-n','gvhmr','python','-m','pip']
commands=[['install','--no-input','--progress-bar','off','numpy==1.23.5','setuptools==69.5.1','wheel','cython'],['install','--no-input','--progress-bar','off','--no-build-isolation','-r','requirements.txt','pytorch-lightning==2.3.0'],['install','--no-build-isolation','-e','.']]
with (root/'logs'/'pip_install_retry.log').open('w') as log:
 for command in commands:
  log.write('COMMAND '+repr(command)+'\n');log.flush()
  p=subprocess.run(base+command,stdout=log,stderr=subprocess.STDOUT)
  print('step',command[0],p.returncode,flush=True)
  if p.returncode: raise SystemExit(p.returncode)
