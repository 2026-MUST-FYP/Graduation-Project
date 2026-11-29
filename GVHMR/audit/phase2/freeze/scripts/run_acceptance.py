from pathlib import Path
import subprocess,threading,time,json
root=Path(__file__).resolve().parents[1];lr='/mnt/d/毕设/调研阶段/splm/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python'
for label,cmd in [('combine64',['-m','tools.demo.combine_badminton','--run-dir',lr+'/results/clip64','--video',lr+'/inputs/clip_64_fullscene_lossless.mp4']),('validate64',[lr+'/scripts/validate_artifacts.py','--run-dir',lr+'/results/clip64','--video',lr+'/inputs/clip_64_fullscene_lossless.mp4'])]:
 t=time.time();samples=[];stop=threading.Event()
 def monitor():
  while not stop.is_set():
   x=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
   samples.append({'wall_time':time.time(),'gpu':x.stdout.strip()});stop.wait(.25)
 thread=threading.Thread(target=monitor);thread.start()
 try:
  with (root/'logs'/f'{label}.log').open('w',encoding='utf-8') as f:
   proc=subprocess.run(['wsl','-d','Ubuntu-22.04','--cd',lr+'/GVHMR','--',py,'-X','utf8','-u',*cmd],stdout=f,stderr=subprocess.STDOUT)
 finally:stop.set();thread.join()
 (root/'results/clip64'/f'nvidia_smi_{label}.json').write_text(json.dumps({'subprocess_seconds':time.time()-t,'samples':samples},indent=2),encoding='utf-8')
 print(label,'exit',proc.returncode,'seconds',time.time()-t,flush=True)
 if proc.returncode:raise SystemExit(proc.returncode)
