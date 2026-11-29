import os,json,csv
from pathlib import Path
import numpy as np
O=Path(os.environ['GVHMR_EXT_OUT']);P=O.parent.parent;tracks=json.loads((O/'all_tracks.json').read_text());prior={}
with (P/'inputs/prior_bbox_and_blur.csv').open(newline='',encoding='utf-8-sig') as f:
 for r in csv.DictReader(f):prior[int(r['frame']),r['player']]=np.array([float(r[k]) for k in ['x1','y1','x2','y2']])
def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);wh=np.maximum(hi-lo,0);inter=wh.prod();return float(inter/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter))
out={}
for who,tid,p in [('near',1,'bottom'),('far',2,'top')]:
 pairs=[]
 for i,fr in enumerate(tracks):
  target=[np.array(d['bbx_xyxy']) for d in fr if d['id']==tid];pairs.append(iou(target[0],prior[i+336,p]) if target and (i+336,p) in prior else 0.)
 v=np.array(pairs);out[who]={'frames':len(v),'prior_iou_mean':float(v.mean()),'prior_iou_min':float(v.min()),'prior_iou_median':float(np.median(v)),'frames_iou_below_0_5':(np.flatnonzero(v<.5)+336).tolist(),'values':v.tolist(),'note':'matched to prior detector boxes, not independently hand-labelled ground truth; numeric ID is scoped to this run'}
(O/'analysis/track_prior_comparison.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps({k:{q:w for q,w in v.items() if q!='values'} for k,v in out.items()},indent=2))