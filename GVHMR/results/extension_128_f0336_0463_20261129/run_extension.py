import subprocess,time,json,threading,sys,os
from pathlib import Path
out=Path(os.environ['GVHMR_EXT_OUT']);linux='/mnt/d/毕设/调研阶段/splm/GVHMR';run=linux+'/results/extension_128_f0336_0463_20261129';repo=linux+'/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python';clip=run+'/clip_128_fullscene_lossless.mp4';all=[]
for player in ['near','far']:
 for stage in ['pose','features','predict','export']:
  stop=threading.Event(); samples=[]
  def monitor():
   while not stop.is_set():
    try:
     r=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5);samples.append({'wall_time':time.time(),'gpu':r.stdout.strip()})
    except Exception as e:samples.append({'error':repr(e)})
    stop.wait(.25)
  cmd=['wsl','-d','Ubuntu-22.04','--cd',repo,'--',py,'-B','-X','utf8','-u','-m','tools.demo.staged_badminton','--stage',stage,'--video',clip,'--run-dir',run,'--player',player,'--prior',linux+'/inputs/prior_bbox_and_blur.csv','--intrinsics',linux+'/inputs/intrinsics_ESTIMATED_1280x720.json','--original-start','336','--batch-size','1']
  print('START',player,stage,flush=True);t=time.perf_counter();thread=threading.Thread(target=monitor);thread.start()
  try:
   with (out/f'{player}_{stage}.log').open('w',encoding='utf-8') as f:
    f.write('COMMAND '+repr(cmd)+'\n');f.flush();p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
  finally:stop.set();thread.join()
  record={'player':player,'stage':stage,'returncode':p.returncode,'subprocess_seconds':time.perf_counter()-t,'samples':samples}
  (out/f'nvidia_smi_{player}_{stage}.json').write_text(json.dumps(record,indent=2),encoding='utf-8');all.append({k:v for k,v in record.items() if k!='samples'});(out/'stage_status.json').write_text(json.dumps(all,indent=2),encoding='utf-8')
  print('FINISH',player,stage,'exit',p.returncode,flush=True)
  if p.returncode:sys.exit(p.returncode)
print('ALL STAGES COMPLETE',flush=True)