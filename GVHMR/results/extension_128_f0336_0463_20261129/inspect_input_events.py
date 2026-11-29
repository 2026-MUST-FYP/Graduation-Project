from pathlib import Path
import os,json,csv,cv2,torch,numpy as np
O=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129');B=O.parent/'clip64';F=O/'analysis';F.mkdir(exist_ok=True)
T={}
for label,run,start in [('old64',B,368),('new128',O,336)]:
 T[label]={}
 for player in ('near','far'):
  bx=torch.load(run/player/'preprocess/bbx.pt',map_location='cpu');kp=torch.load(run/player/'preprocess/vitpose.pt',map_location='cpu').numpy();res=torch.load(run/player/'hmr4d_results.pt',map_location='cpu');cam=res['net_outputs']['model_output']['pred_cam'][0].numpy();T[label][player]=(bx,kp,cam)
report={'video_overlap_frame_check':{},'events':{},'overlap_input_comparison':{},'preexport_consistency':{},'notes':['input box is temporally smoothed; ViTPose is a prediction, not ground truth','bbox and feature differences make overlap comparison a total-pipeline comparison','root frame is camera-space pre-export, not independently measured depth']}
orig=cv2.VideoCapture(str(O/'clip_128_fullscene_lossless.mp4'));old=cv2.VideoCapture(str(O.parent.parent/'inputs/clip_64_fullscene_lossless.mp4'))
for f in range(368,432):
 orig.set(cv2.CAP_PROP_POS_FRAMES,f-336);ok,a=orig.read();old.set(cv2.CAP_PROP_POS_FRAMES,f-368);ok2,b=old.read();report['video_overlap_frame_check'][str(f)]={'ok':bool(ok and ok2),'max_abs_bgr':int(np.max(np.abs(a.astype(int)-b.astype(int)))) if ok and ok2 else None}
orig.release();old.release()
for label,start in [('old64',368),('new128',336)]:
 for who,frame in [('near',376),('far',408)]:
  bx,kp,cam=T[label][who];i=frame-start;box=bx['bbx_xys'].numpy();obs=bx['observed'].numpy(); rawids=bx['raw_frame_ids'].numpy(); p=kp[i-1];q=kp[i];vis=(p[:,2]>.5)&(q[:,2]>.5);disp=np.linalg.norm(q[:,:2]-p[:,:2],axis=1)
  report['events'][label+'_'+who]={'pair':[frame-1,frame],'same_track_id':int(bx['track_id']),'both_observed':bool(obs[i-1] and obs[i]),'box_xys_before':box[i-1].tolist(),'box_xys_after':box[i].tolist(),'box_delta_xys':(box[i]-box[i-1]).tolist(),'keypoint_motion_px_visible_mean':float(disp[vis].mean()) if vis.any() else None,'keypoint_motion_px_visible_max':float(disp[vis].max()) if vis.any() else None,'visible_both':int(vis.sum()),'pred_cam_before':cam[i-1].tolist(),'pred_cam_after':cam[i].tolist(),'pred_scale_delta':float(cam[i,0]-cam[i-1,0]),'tz_formula':'2*fx/(pred_scale*bbox_size)'}
for label,run in [('old64',B),('new128',O)]:
 for who in ('near','far'):
  stored=torch.load(run/who/'hmr4d_results.pt',map_location='cpu')['smpl_params_incam']['transl'].numpy()
  with np.load(run/who/'smplx_params_incam.npz') as z: exported=z['transl']
  report['preexport_consistency'][label+'_'+who]={'max_abs_translation_difference':float(np.max(np.abs(stored-exported))),'exact_equal':bool(np.array_equal(stored,exported))}
for who in ('near','far'):
 bx,kp,cam=T['old64'][who];by,kq,cq=T['new128'][who];x=bx['bbx_xys'].numpy();y=by['bbx_xys'].numpy()[32:96];d=np.linalg.norm(x[:,:2]-y[:,:2],axis=1);qd=np.linalg.norm(kp[:,:,:2]-kq[32:96,:,:2],axis=2);valid=(kp[:,:,2]>.5)&(kq[32:96,:,2]>.5)
 report['overlap_input_comparison'][who]={'bbox_center_difference_px_median_max':np.percentile(d,[50,100]).tolist(),'bbox_size_abs_difference_px_median_max':np.percentile(np.abs(x[:,2]-y[:,2]),[50,100]).tolist(),'vitpose_difference_px_visible_mean_p95': [float(qd[valid].mean()),float(np.percentile(qd[valid],95))] if valid.any() else None,'same_selected_track_number':bool(bx['track_id']==by['track_id'])}
(F/'input_event_diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))