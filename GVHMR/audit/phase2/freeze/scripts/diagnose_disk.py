from pathlib import Path
import subprocess,shutil,json
root=Path(r'D:\毕设\调研阶段\splm\GVHMR')
records={'windows_disks':{d:dict(zip(['total','used','free'],shutil.disk_usage(d))) for d in ['C:/','D:/']}}
for name,args in [('df',['df','-h']),('processes',['ps','-eo','pid,comm,args']),('mount',['findmnt','/']),('dmesg',['dmesg','--level=err,warn'])]:
 p=subprocess.run(['wsl','-d','Ubuntu-22.04','--']+args,capture_output=True,timeout=30)
 text=p.stdout.decode('utf-8',errors='replace')+p.stderr.decode('utf-8',errors='replace')
 records[name]=text[-12000:] if name=='dmesg' else text
print(json.dumps(records,ensure_ascii=False,indent=2))
(root/'logs'/'disk_diagnostic.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
