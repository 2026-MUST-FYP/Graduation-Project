import subprocess,time,threading,json,os,sys
from pathlib import Path
O=Path(os.environ['GVHMR_CONTROL_OUT']);base='/mnt/d/毕设/调研阶段/splm/GVHMR';script=base+'/results/sequence_length_control_64_128_20261129/export_control_geometry.py'
for who in ['near','far']:
 stop=threading.Event();samples=[]
 def monitor():
  while not stop.is_set():
   try:
    r=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5);samples.append({'time':time.time(),'raw':r.stdout.strip()})
   except Exception as e:samples.append({'error':repr(e)})
   stop.wait(.25)
 command=['wsl','-d','Ubuntu-22.04','--cd',base+'/GVHMR','--','/home/zp/gvhmr-conda/envs/gvhmr/bin/python','-B','-X','utf8','-u',script,who]
 print('START',who,flush=True);t=time.perf_counter();th=threading.Thread(target=monitor);th.start()
 try:
  with (O/who/'geometry.log').open('w',encoding='utf-8') as f:
   f.write('COMMAND '+repr(command)+'\n');f.flush();p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 finally:stop.set();th.join()
 data={'returncode':p.returncode,'subprocess_seconds':time.perf_counter()-t,'samples':samples};(O/who/'geometry_gpu_samples.json').write_text(json.dumps(data,indent=2),encoding='utf-8');print('FINISH',who,p.returncode,flush=True)
 if p.returncode:sys.exit(p.returncode)