from pathlib import Path
import requests, subprocess, json
root=Path(r'D:\毕设\调研阶段\splm\GVHMR')
s=requests.Session()
r=s.get('https://api.github.com/repos/conda-forge/miniforge/releases/latest',timeout=60);r.raise_for_status()
data=r.json();asset=next(a for a in data['assets'] if a['name']=='Miniforge3-Linux-x86_64.sh')
p=root/'inputs'/asset['name']
print('Miniforge',data['tag_name'],asset['size'],flush=True)
with s.get(asset['browser_download_url'],stream=True,timeout=120) as r:
 r.raise_for_status()
 with p.open('wb') as f:
  for chunk in r.iter_content(1024*1024): f.write(chunk)
(root/'audit'/'miniforge_source.json').write_text(json.dumps({'release':data['tag_name'],'asset':asset},indent=2),encoding='utf-8')
linux='/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/'+p.name
cmd=['wsl','-d','Ubuntu-22.04','--','bash',linux,'-b','-p','/home/zp/gvhmr-conda']
with (root/'logs'/'conda_bootstrap.log').open('w') as f:
 rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
print('installer exit',rc,flush=True)
if rc: raise SystemExit(rc)
cmd=['wsl','-d','Ubuntu-22.04','--','/home/zp/gvhmr-conda/bin/conda','create','-y','-n','gvhmr','python=3.10','pip','setuptools=69.5.1','gxx_linux-64','ffmpeg']
with (root/'logs'/'conda_create.log').open('w') as f:
 rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
print('env create exit',rc,flush=True)
