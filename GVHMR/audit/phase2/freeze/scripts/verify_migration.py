from pathlib import Path
import subprocess,json,winreg
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');records={}
for name,cmd in [('filesystem',['df','-h','/','/tmp','/home/zp/gvhmr-conda']),('gpu',['/usr/lib/wsl/lib/nvidia-smi']),('python',['/home/zp/gvhmr-conda/envs/gvhmr/bin/python','-c','import sys,os; from pathlib import Path; print(sys.version); p=Path("/home/zp/gvhmr-conda/.io_check");p.write_text("test"); print(p.read_text()); p.unlink()']),('pip',['/home/zp/gvhmr-conda/envs/gvhmr/bin/python','-m','pip','check'])]:
 p=subprocess.run(['wsl','-d','Ubuntu-22.04','--']+cmd,capture_output=True,timeout=50)
 txt=(p.stdout+p.stderr).decode('utf-8',errors='replace');records[name]={'exit':p.returncode,'output':txt};print(name,p.returncode,txt[:3500],flush=True)
base=winreg.OpenKey(winreg.HKEY_CURRENT_USER,r'Software\Microsoft\Windows\CurrentVersion\Lxss')
for i in range(winreg.QueryInfoKey(base)[0]):
 k=winreg.OpenKey(base,winreg.EnumKey(base,i))
 if winreg.QueryValueEx(k,'DistributionName')[0]=='Ubuntu-22.04': records['Ubuntu_base_path']=winreg.QueryValueEx(k,'BasePath')[0]
(r/'logs'/'wsl_recovery_check.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
