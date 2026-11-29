from pathlib import Path
import subprocess,shutil,winreg,json,time
root=Path(r'D:\毕设\调研阶段\splm\GVHMR');target=Path(r'D:\WSL\Ubuntu-22.04')
assert str(target.resolve())==r'D:\WSL\Ubuntu-22.04'
if target.exists() and any(target.iterdir()): raise RuntimeError('Destination is non-empty; refusing migration')
assert shutil.disk_usage('D:/').free>25*2**30
base=winreg.OpenKey(winreg.HKEY_CURRENT_USER,r'Software\Microsoft\Windows\CurrentVersion\Lxss');source=None
for i in range(winreg.QueryInfoKey(base)[0]):
 key=winreg.OpenKey(base,winreg.EnumKey(base,i))
 if winreg.QueryValueEx(key,'DistributionName')[0]=='Ubuntu-22.04': source=winreg.QueryValueEx(key,'BasePath')[0]
assert source==r'C:\Users\hongji\AppData\Local\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState',source
info={'source':source,'destination':str(target),'vhd_bytes':(Path(source)/'ext4.vhdx').stat().st_size,'user_authorized':True,'method':'wsl --manage Ubuntu-22.04 --move'}
(root/'audit'/'wsl_migration.json').write_text(json.dumps(info,indent=2))
target.parent.mkdir(parents=True,exist_ok=True)
with (root/'logs'/'wsl_migration.log').open('w',encoding='utf-8') as log:
 for cmd in [['wsl','--terminate','Ubuntu-22.04'],['wsl','--manage','Ubuntu-22.04','--move',str(target)]]:
  print('RUN',cmd,flush=True);log.write('COMMAND '+repr(cmd)+'\n');log.flush();t=time.time()
  p=subprocess.run(cmd,capture_output=True)
  for blob in [p.stdout,p.stderr]:
   if blob: log.write(blob.decode('utf-16-le' if b'\x00' in blob[:100] else 'utf-8',errors='replace'))
  log.write(f'EXIT {p.returncode} SECONDS {time.time()-t:.2f}\n');log.flush()
  print('EXIT',p.returncode,flush=True)
  if p.returncode: raise SystemExit(p.returncode)
print('Disk free GiB',{d:shutil.disk_usage(d).free/2**30 for d in ['C:/','D:/']},flush=True)
