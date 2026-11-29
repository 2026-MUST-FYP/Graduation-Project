import csv, json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RALLY = ROOT/'data/real_rally_001'
OUT = ROOT/'outputs/shuttle_diagnostic_20261016'
OUT.mkdir(exist_ok=True)
rows = list(csv.DictReader((RALLY/'trajectory.csv').open(encoding='utf-8-sig')))
points = {int(r['Frame']):r for r in rows}
cap = cv2.VideoCapture(str(RALLY/'video.mp4'))
assert len(points)==517 and list(points)==list(range(517))
tiles=[]; measures=[]
for f in range(517):
    ok,bgr=cap.read()
    assert ok
    r=points[f]; x,y=int(float(r['X'])),int(float(r['Y']))
    visible=int(float(r['Visibility']))>0 and 20<x<1260 and 20<y<700
    if not visible: continue
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    patch=gray[y-16:y+17,x-16:x+17].astype(float)
    yy,xx=np.mgrid[-16:17,-16:17]; rad=np.hypot(xx,yy)
    contrast=float(np.max(patch[rad<=3])-np.median(patch[(rad>=8)&(rad<=15)]))
    measures.append(dict(frame=f,x=x,y=y,visibility=r['Visibility'],contrast=contrast))
    if f<28 or f>460 or f%4: continue
    crop=bgr[max(0,y-32):y+32,max(0,x-32):x+32]
    crop=cv2.resize(crop,(160,160),interpolation=cv2.INTER_NEAREST)
    # Mark outside the target; leave its center unobscured.
    cv2.line(crop,(80,60),(80,70),(0,0,255),1)
    cv2.line(crop,(60,80),(70,80),(0,0,255),1)
    tile=np.full((184,160,3),245,np.uint8); tile[24:]=crop
    cv2.putText(tile,f'f{f} ({x},{y})',(3,16),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,0,0),1)
    tiles.append(tile)
cap.release()
for page in range((len(tiles)+47)//48):
    canvas=np.full((6*184,8*160,3),255,np.uint8)
    for i,tile in enumerate(tiles[page*48:(page+1)*48]):
        r,c=divmod(i,8);canvas[r*184:(r+1)*184,c*160:(c+1)*160]=tile
    (OUT/f'scout_{page+1}.png').write_bytes(cv2.imencode('.png',canvas)[1].tobytes())
scores={m['frame']:m['contrast'] for m in measures}
windows=[]
for start in range(30,420):
    values=[scores.get(f,-999) for f in range(start,start+32)]
    if min(values)>-900:
        windows.append(dict(start=start,end=start+31,median_contrast=float(np.median(values)),q10=float(np.percentile(values,10))))
windows.sort(key=lambda x:x['q10'],reverse=True)
(OUT/'selection_candidates.json').write_text(json.dumps(windows[:30],indent=2),encoding='utf-8')
with (OUT/'rgb_visibility_metrics.csv').open('w',newline='',encoding='utf-8') as fp:
    w=csv.DictWriter(fp,fieldnames=list(measures[0]));w.writeheader();w.writerows(measures)
print(json.dumps({'csv_rows':len(rows),'valid_visible_points':len(measures),'top_windows':windows[:8]}))
