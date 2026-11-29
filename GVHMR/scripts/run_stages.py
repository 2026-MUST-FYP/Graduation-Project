import argparse,subprocess,time,json,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1];linuxroot='/mnt/d/毕设/调研阶段/splm/GVHMR';repo=linuxroot+'/GVHMR';py='/home/zp/gvhmr-conda/envs/gvhmr/bin/python'
p=argparse.ArgumentParser();p.add_argument('--frames',type=int,choices=[16,64],default=16);p.add_argument('--player',choices=['near','far'],default='near');p.add_argument('--stages',nargs='+',default=['track','pose','features','predict','export']);a=p.parse_args()
video='clip_16_f0368_0383_fullscene_lossless.mp4' if a.frames==16 else 'clip_64_fullscene_lossless.mp4'
run=root/'results'/f'clip{a.frames}';run.mkdir(parents=True,exist_ok=True)
for stage in a.stages:
 stem=f'{a.player}_{stage}';log=root/'logs'/f'clip{a.frames}_{stem}.log';samples=[];stop=threading.Event()
 def monitor():
  while not stop.is_set():
   try:
    r=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
    samples.append({'wall_time':time.time(),'gpu':r.stdout.strip()})
   except Exception as e: samples.append({'error':str(e)})
   stop.wait(.25)
 thread=threading.Thread(target=monitor);thread.start();t=time.time()
 cmd=['wsl','-d','Ubuntu-22.04','--cd',repo,'--',py,'-X','utf8','-u','-m','tools.demo.staged_badminton','--stage',stage,'--video',linuxroot+'/inputs/'+video,'--run-dir',linuxroot+f'/results/clip{a.frames}','--player',a.player,'--prior',linuxroot+'/inputs/prior_bbox_and_blur.csv','--intrinsics',linuxroot+'/inputs/intrinsics_ESTIMATED_1280x720.json']
 print('START',a.frames,stem,flush=True)
 try:
  with log.open('w',encoding='utf-8') as f:
   f.write('COMMAND '+repr(cmd)+'\n');f.flush();result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 finally: stop.set();thread.join()
 (run/f'nvidia_smi_{stem}.json').write_text(json.dumps({'subprocess_seconds':time.time()-t,'samples':samples},indent=2))
 print('FINISH',stem,'exit',result.returncode,'seconds',round(time.time()-t,2),flush=True)
 if result.returncode: raise SystemExit(result.returncode)
