from pathlib import Path
import os,subprocess,urllib.request,urllib.parse,json,requests,time,shutil
ROOT=Path(__file__).resolve().parents[1]
proxies=urllib.request.getproxies()
print('Configured proxy hosts:',{k:urllib.parse.urlparse(v).hostname for k,v in proxies.items() if k in ['http','https']})
print('D drive free GiB:',round(shutil.disk_usage(ROOT).free/2**30,2))
for url in ['https://github.com/zju3dv/GVHMR.git/info/refs?service=git-upload-pack','https://repo.anaconda.com/miniconda/','https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/pytorch3d-0.7.6-cp310-cp310-linux_x86_64.whl']:
 try:
  r=requests.head(url,timeout=20,allow_redirects=True); print(urllib.parse.urlparse(url).netloc,r.status_code,r.headers.get('Content-Length'))
 except Exception as e: print(type(e).__name__,str(e)[:150])
env=os.environ.copy()
for key in ['http','https']:
 if key in proxies:env[key.upper()+'_PROXY']=proxies[key]
p=subprocess.run(['git','clone','https://github.com/zju3dv/GVHMR.git',str(ROOT/'GVHMR')],env=env,capture_output=True)
(ROOT/'logs/git_clone_configured_proxy.log').write_bytes(p.stdout+p.stderr); print((p.stdout+p.stderr).decode('utf-8',errors='replace'));print('git exit',p.returncode)
