from pathlib import Path
import subprocess,time,json,threading
root=Path(r'D:\毕设\调研阶段\splm\GVHMR');repo='/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python'
commands=[['-m','pip','check'],['-c','import torch,torchvision,pytorch3d,cv2,lightning; print(torch.__version__,torchvision.__version__,pytorch3d.__version__,cv2.__version__,lightning.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name()); print(torch.cuda.mem_get_info()); import tools.demo.demo; print("DEMO_IMPORT_OK")']]
with (root/'logs'/'environment_check.log').open('w') as f:
 for args in commands:
  p=subprocess.run(['wsl','-d','Ubuntu-22.04','--cd',repo,'--',py]+args,stdout=f,stderr=subprocess.STDOUT)
  print('exit',p.returncode,flush=True)
