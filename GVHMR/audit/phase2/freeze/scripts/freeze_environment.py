from pathlib import Path
import subprocess,json,shutil,winreg
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');linux='/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python'
for name,command in [('pip_freeze.txt',[py,'-m','pip','freeze']),('conda_explicit.txt',['/home/zp/gvhmr-conda/bin/conda','list','-n','gvhmr','--explicit'])]:
 with (r/'audit'/name).open('w',encoding='utf-8') as f:
  subprocess.run(['wsl','-d','Ubuntu-22.04','--cd',linux,'--']+command,stdout=f,stderr=subprocess.STDOUT,check=True)
state={'wsl_vhdx':r'D:\WSL\Ubuntu-22.04\ext4.vhdx','linux_conda_prefix':'/home/zp/gvhmr-conda/envs/gvhmr','physical_env_drive':'D','free_disk_gib':{d:shutil.disk_usage(d).free/2**30 for d in ['C:/','D:/']},'official_commit':'ee960bb6e2ea2d381aa97f08e9b71ef320b624b1','python':'3.10.22','torch':'2.3.0+cu121','torchvision':'0.18.0+cu121','pytorch3d':'0.7.6','geometry_tests_passed':True,'near16_mesh_passed':True,'calibrated_experiment':False}
(r/'audit'/'environment_verified.json').write_text(json.dumps(state,indent=2))
print(state)
