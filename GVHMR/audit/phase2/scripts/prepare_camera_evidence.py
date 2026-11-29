"""Camera evidence preparation; no PnP, no network, no claimed calibration."""
from pathlib import Path
import os,json,csv,shutil,hashlib,subprocess
import cv2,numpy as np
ROOT=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');OUT=ROOT/'audit/phase2/camera';OUT.mkdir(exist_ok=True)
MONO=Path('/mnt/d/毕设/调研阶段/test_MonoTrack');D=MONO/'data/TrackNetV2/real_rally_work/real_rally_001';OLD=MONO/'monotrack/diagnostics/real_rally_001_calibration_time_validation'
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
evidence=OUT/'source_evidence';evidence.mkdir(exist_ok=True);sources=[]
for p in [D/'manifest.json',D/'court.out',OLD/'calibration_audit.json',OLD/'calibration_candidates.npz',OLD/'independent_visual_check_points.csv',OLD/'heldout_calibration_errors.csv',OLD/'pole_2px_sensitivity.csv',OLD/'REPORT.md',OLD/'video_and_frame_index_audit.json']:
 shutil.copy2(p,evidence/p.name);sources.append({'path':str(p),'sha256':sha(p),'copied_to':str(evidence/p.name)})
write(OUT/'source_file_provenance.json',sources)
source=MONO/'data/TrackNetV2/raw/Shuttlecock-Trajectory-Dataset/Test/match1/video/1_05_02.mp4';clip=ROOT/'inputs/clip_64_fullscene_lossless.mp4'
ff='/home/zp/gvhmr-conda/envs/gvhmr/bin/ffprobe';r=subprocess.run([ff,'-v','error','-show_format','-show_streams','-of','json',str(source)],capture_output=True,check=True);(OUT/'original_video_ffprobe.json').write_bytes(r.stdout)
cap=cv2.VideoCapture(str(source));frames={}
for i in [0,29,129,258,368,370,400,431,516]:
 cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=cap.read();assert ok;frames[i]=im
cap.release();c=cv2.VideoCapture(str(clip));equality=[]
for i in [0,2,32,63]:
 c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=c.read();assert ok;diff=np.abs(im.astype(int)-frames[i+368].astype(int));equality.append({'clip_frame':i,'original_frame':i+368,'decoded_BGR_max_abs_diff':int(diff.max()),'decoded_BGR_mean_abs_diff':float(diff.mean())})
c.release();write(OUT/'video_identity.json',{'source':str(source),'sha256':sha(source),'local_working_video_sha256':sha(D/'video.mp4'),'clip':str(clip),'comparison':equality,'dataset_page':'https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw','identified_dataset_item':'Test/match1/video/1_05_02.mp4','dataset_description':'Test match 1: Jonatan Christie vs CHOU Tien Chen, 2019 Australian International Semi-Finals (as named by dataset authors)','true_intrinsics_found':False})
with (OLD/'independent_visual_check_points.csv').open() as f:points=list(csv.DictReader(f))
rows=[]
for i,p in enumerate(points):
 rows.append({'id':f'P{i+1:02d}','feature':p['feature'],'u':float(p['pixel_X']),'v':float(p['pixel_Y']),'X_m':float(p['world_X']),'Y_m':13.4-float(p['world_Y']),'Z_m':float(p['world_Z']),'source_frame':29,'source':'existing independent visual picks','nominal_pixel_uncertainty':4.0,'review_required':True,'line_edge_or_center':'unspecified in existing labels; must refine','world_geometry_status':'nominal standard line locations, not precision surveyed points'})
raw=np.loadtxt(D/'court.out',delimiter=';');raw_names=['near_singles_left','far_singles_left','far_singles_right','near_singles_right','left_pole_top','right_pole_top'];xyz=[[.46,0,0],[.46,13.4,0],[5.64,13.4,0],[5.64,0,0],[0,6.7,1.55],[6.1,6.7,1.55]]
for i,(uv,name,w) in enumerate(zip(raw,raw_names,xyz)):
 rows.append({'id':f'L{i+1:02d}','feature':name,'u':float(uv[0]),'v':float(uv[1]),'X_m':w[0],'Y_m':w[1],'Z_m':w[2],'source_frame':29,'source':'legacy court.out; singles identity is a documented hypothesis','nominal_pixel_uncertainty':None,'review_required':True,'line_edge_or_center':'unspecified; pole axis/top needs review','world_geometry_status':'hypothesis; never verified calibration'})
with (OUT/'court_correspondences_review_required.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
world=np.array([[x['X_m'],x['Y_m']] for x in rows[:12]]);pix=np.array([[x['u'],x['v']] for x in rows[:12]])
H,_=cv2.findHomography(world,pix,method=0)
def proj(x):
 q=np.c_[np.atleast_2d(x),np.ones(len(np.atleast_2d(x)))]@H.T;return q[:,:2]/q[:,2:]
err=np.linalg.norm(proj(world)-pix,axis=1);loo=[]
for i in range(12):
 ix=np.arange(12)!=i;h,_=cv2.findHomography(world[ix],pix[ix],0);q=h@np.r_[world[i],1];loo.append(float(np.linalg.norm(q[:2]/q[2]-pix[i])))
write(OUT/'ground_homography_DIAGNOSTIC_NOT_CALIBRATION.json',{'H_courtXY_to_pixels':H.tolist(),'fit_points':12,'fit_error_px':err.tolist(),'leave_one_out_error_px':loo,'fit_median_px':float(np.median(err)),'loo_median_px':float(np.median(loo)),'K_estimated':False,'extrinsics_estimated':False,'warning':'A planar image mapping, NOT recovered intrinsics or camera pose; all labels require edge/center review.'})
lines=[]
for x in [0,.46,5.64,6.1]:lines.append(([x,0],[x,13.4]))
for y in [0,.76,4.72,8.68,12.64,13.4]:lines.append(([0,y],[6.1,y]))
lines += [([3.05,0],[3.05,4.72]),([3.05,8.68],[3.05,13.4])]
write(OUT/'nominal_court_geometry.json',{'coordinate_definition':'Right handed: origin near-left doubles outer corner; X to near-right corner; Y toward far baseline; Z upward','dimensions_m':{'doubles_width':6.1,'length':13.4,'singles_width':5.18,'line_width':.04,'net_Y':6.7,'short_service_Y':[4.72,8.68],'doubles_long_service_Y':[.76,12.64],'singles_side_X':[.46,5.64],'post_height':1.55,'net_center_height':1.524},'nominal_lines_XY':lines,'precision_note':'Nominal schematic positions; do not mix painted-line outer edges with centerlines. Existing +/-4px picks and line-edge conventions must be refined before metric calibration. BWF diagram has 40mm lines.','legacy_to_new_coordinates':'X_new=X_old; Y_new=13.4-Y_old; Z_new=Z_old. This is a change from legacy physical axis convention; do not insert a reflection matrix as a rotation into OpenCV.'})
for frame_id in [29,368,400,431]:
 im=frames[frame_id].copy()
 for a,b in lines:
  uv=proj([a,b]);cv2.line(im,tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(uv[1]).astype(int)),(50,200,240),1)
 for r in rows:
  uv=(int(r['u']),int(r['v']));color=(0,255,0) if r['id'].startswith('P') else (255,0,255);cv2.circle(im,uv,5,color,2);cv2.putText(im,r['id'],(uv[0]+5,max(15,uv[1]-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
 cv2.putText(im,f'frame {frame_id} | P: prior approx picks; L: legacy hypotheses | NOT CALIBRATED',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
 cv2.imwrite(str(OUT/f'court_annotation_review_frame_{frame_id:04d}.jpg'),im)
# Template consistency is an image stability diagnostic, not calibration or new labels.
ref=cv2.cvtColor(frames[29],cv2.COLOR_BGR2GRAY);checks=[]
for r in rows[:12]:
 x,y=int(r['u']),int(r['v']);half=12;search=10
 if x-half-search<0 or y-half-search<0 or x+half+search>=1280 or y+half+search>=720:continue
 template=ref[y-half:y+half+1,x-half:x+half+1]
 for frame_id in [0,129,258,368,400,431,516]:
  gray=cv2.cvtColor(frames[frame_id],cv2.COLOR_BGR2GRAY);roi=gray[y-half-search:y+half+search+1,x-half-search:x+half+search+1];score=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED);_,mx,_,loc=cv2.minMaxLoc(score);checks.append({'point_id':r['id'],'frame':frame_id,'dx_px':loc[0]-search,'dy_px':loc[1]-search,'NCC':mx,'accepted_for_stability_diagnostic':mx>.8})
with (OUT/'static_scene_template_checks.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=checks[0]);w.writeheader();w.writerows(checks)
print(json.dumps({'correspondences':len(rows),'ground_fit_median_px':float(np.median(err)),'ground_loo_median_px':float(np.median(loo)),'true_K_found':False,'no_PnP_run':True,'frame_identity':equality},indent=2))
