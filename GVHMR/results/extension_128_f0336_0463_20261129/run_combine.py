from pathlib import Path
import os,time,json,subprocess,threading,sys
out=Path(os.environ['GVHMR_EXT_OUT']);base='/mnt/d/毕设/调研阶段/splm/GVHMR';run=base+'/results/extension_128_f0336_0463_20261129';cmd=['wsl','-d','Ubuntu-22.04','--cd',base+'/GVHMR','--','/home/zp/gvhmr-conda/envs/gvhmr/bin/python','-B','-X','utf8','-u','-m','tools.demo.combine_badminton','--run-dir',run,'--video',run+'/clip_128_fullscene_lossless.mp4'];stop=threading.Event();s=[]
def mon():
 while not stop.is_set():
  try:
   p=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5);s.append({'wall_time':time.time(),'gpu':p.stdout.strip()})
  except Exception as e:s.append({'error':repr(e)})
  stop.wait(.25)
t=time.perf_counter();th=threading.Thread(target=mon);th.start()
try:
 with (out/'combine.log').open('w',encoding='utf-8') as f:f.write('COMMAND '+repr(cmd)+'\n');f.flush();p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
finally:stop.set();th.join()
record={'returncode':p.returncode,'subprocess_seconds':time.perf_counter()-t,'samples':s};(out/'nvidia_smi_combine.json').write_text(json.dumps(record,indent=2));print(json.dumps({k:v for k,v in record.items() if k!='samples'}));sys.exit(p.returncode)