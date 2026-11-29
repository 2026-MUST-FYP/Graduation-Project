"""Staged official GVHMR inference, with explicit athlete selection and metrics."""
import argparse, csv, json, time, traceback
from pathlib import Path
import numpy as np
import torch


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def model_info(model):
    return {"parameter_count": sum(p.numel() for p in model.parameters()),
            "parameter_bytes": sum(p.numel()*p.element_size() for p in model.parameters()),
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()})}


def iou(a, b):
    lo=np.maximum(a[:2], b[:2]); hi=np.minimum(a[2:], b[2:]); wh=np.maximum(hi-lo, 0)
    inter=wh.prod(); return float(inter / max(1., np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))


def track(args, metrics):
    from hmr4d.utils.preproc.tracker import Tracker
    from hmr4d.utils.video_io_utils import get_video_lwh
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.net_utils import moving_average_smooth
    tracker=Tracker(); metrics.update(model_info(tracker.yolo.model))
    history=tracker.track(args.video)
    dump(args.run_dir/'all_tracks.json', [[dict(id=int(d['id']),bbx_xyxy=d['bbx_xyxy'].tolist()) for d in fr] for fr in history])
    ids,boxes,order=Tracker.sort_track_length(history,args.video)
    n,w,h=get_video_lwh(args.video); assert len(history)==n
    priors={p:{} for p in ['near','far']}
    with open(args.prior, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            ix=int(row['frame'])-args.original_start
            if 0<=ix<n:
                player={'bottom':'near','top':'far'}[row['player']]
                priors[player][ix]=np.array([float(row[k]) for k in ['x1','y1','x2','y2']])
    scores={p:{} for p in priors}
    for p in priors:
        for tid in order:
            scores[p][tid]=sum(iou(b,priors[p][f]) for f,b in zip(ids[tid],boxes[tid]) if f in priors[p])/n
    pairs=[(scores['near'][a]+scores['far'][b],a,b) for a in order for b in order if a!=b]
    if not pairs: raise RuntimeError('Fewer than two independent tracks; inspect all_tracks.json')
    _,near,far=max(pairs); selected={'near':near,'far':far}
    summary={'frame_count':n,'width':w,'height':h,'selected_ids':selected,'selection_scores':scores,'all_track_lengths':{str(k):len(v) for k,v in ids.items()},'players':{}}
    for player,tid in selected.items():
        if scores[player][tid]<0.3: raise RuntimeError(f'Ambiguous athlete selection: {player} ID {tid}; inspect history')
        frame_ids=np.array(ids[tid]); raw=np.array(boxes[tid]); observed=np.zeros(n,bool);observed[frame_ids]=True
        dense=np.stack([np.interp(np.arange(n),frame_ids,raw[:,j]) for j in range(4)],-1)
        dense=torch.tensor(dense,dtype=torch.float32)
        dense=moving_average_smooth(dense,window_size=5,dim=0)
        dense=moving_average_smooth(dense,window_size=5,dim=0)
        crop=get_bbx_xys_from_xyxy(dense,base_enlarge=1.2).float()
        folder=args.run_dir/player/'preprocess';folder.mkdir(parents=True,exist_ok=True)
        torch.save({'bbx_xyxy':dense,'bbx_xys':crop,'track_id':int(tid),'observed':torch.from_numpy(observed),'raw_frame_ids':torch.from_numpy(frame_ids),'raw_bbx_xyxy':torch.from_numpy(raw)},folder/'bbx.pt')
        with (folder/'bboxes.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['clip_frame','original_frame','track_id','observed','x1','y1','x2','y2'])
            for i,box in enumerate(dense.tolist()): writer.writerow([i,i+args.original_start,tid,bool(observed[i]),*box])
        runs=[];run=0
        for v in observed:
            if not v: run+=1
            else: runs.append(run);run=0
        runs.append(run)
        summary['players'][player]={'track_id':int(tid),'detected_frames':int(observed.sum()),'missing_frames':np.flatnonzero(~observed).tolist(),'longest_missing_run':max(runs),'coverage':float(observed.mean()),'raw_bbox_height_min_median_max':np.percentile(raw[:,3]-raw[:,1],[0,50,100]).tolist(),'selected_id_changes':0,'identity_evidence':'single official tracker ID, matched to prior athlete boxes; requires visual review','smoothing':'official two moving averages, window 5'}
    dump(args.run_dir/'tracking_summary.json',summary)
    # Full-frame review of all people; selected athletes have names and consistent colors.
    import cv2
    from hmr4d.utils.video_io_utils import get_video_reader,get_writer
    reader=get_video_reader(args.video);writer=get_writer(str(args.run_dir/'tracking_overlay.mp4'),fps=30,crf=17)
    for i,frame in enumerate(reader):
        for d in history[i]:
            label=next((p for p,t in selected.items() if t==d['id']), 'excluded')
            color={'near':(255,100,50),'far':(40,180,255),'excluded':(180,180,180)}[label]
            x1,y1,x2,y2=map(int,d['bbx_xyxy']);cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f"{label} ID {d['id']}",(x1,max(y1-8,15)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
        writer.write_frame(frame)
        if i in [0,n//2,n-1]: cv2.imwrite(str(args.run_dir/f'tracking_{i:04d}.jpg'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
    writer.close();reader.close()
    metrics['selected_tracks']=summary['players']


def config(args):
    from hydra import initialize_config_module,compose
    from hmr4d.configs import register_store_gvhmr
    register_store_gvhmr()
    with initialize_config_module(version_base='1.3',config_module='hmr4d.configs'):
        cfg=compose(config_name='demo',overrides=[f'video_name={args.player}','static_cam=true','preproc_batch_size=1','img_ds=1.0'])
    cfg.output_root=args.run_dir.as_posix()  # assign paths directly: Hydra override lexer rejects unquoted Unicode
    cfg.video_path=args.video
    if args.intrinsics: cfg.intrinsics_path=str(Path(args.intrinsics).resolve())
    Path(cfg.preprocess_dir).mkdir(parents=True,exist_ok=True)
    return cfg


@torch.no_grad()
def preprocess(args, metrics):
    folder=args.run_dir/args.player/'preprocess';bbx=torch.load(folder/'bbx.pt')['bbx_xys']
    if args.stage=='pose':
        from hmr4d.utils.preproc.vitpose import VitPoseExtractor
        m=VitPoseExtractor();metrics.update(model_info(m.pose))
        result=m.extract(args.video,bbx,img_ds=1.0,batch_size=args.batch_size)
        assert result.shape==(len(bbx),17,3)
        torch.save(result,folder/'vitpose.pt')
        metrics['flip_test']=m.flip_test
    else:
        from hmr4d.utils.preproc.vitfeat_extractor import Extractor
        m=Extractor();metrics.update(model_info(m.extractor))
        result=m.extract_video_features(args.video,bbx,img_ds=1.0,batch_size=args.batch_size)
        assert result.shape==(len(bbx),1024)
        torch.save(result,folder/'vit_features.pt')
    assert torch.isfinite(result).all()
    metrics['output_shape']=list(result.shape)


@torch.no_grad()
def predict(args, metrics):
    from hydra.utils import instantiate
    from tools.demo.demo import load_data_dict
    from hmr4d.utils.net_utils import detach_to_cpu
    cfg=config(args); data=load_data_dict(cfg)
    model=instantiate(cfg.model,_recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path);model=model.eval().cuda()
    metrics.update(model_info(model))
    torch.cuda.synchronize();t=time.perf_counter()
    result=model.predict(data,static_cam=True)
    torch.cuda.synchronize();metrics['predict_seconds']=time.perf_counter()-t
    result=detach_to_cpu(result)
    for space in ['incam','global']:
        assert all(torch.isfinite(v).all() for v in result['smpl_params_'+space].values())
    torch.save(result,cfg.paths.hmr4d_results)
    for space in ['incam','global']:
        np.savez_compressed(Path(cfg.output_dir)/f'smplx_params_{space}.npz',**{k:v.numpy() for k,v in result['smpl_params_'+space].items()},K_fullimg=result['K_fullimg'].numpy(),original_frame_ids=np.arange(len(data['kp2d']))+args.original_start)
    metrics['frame_count']=int(data['length'])


@torch.no_grad()
def export(args, metrics):
    import cv2
    from hmr4d.utils.smplx_utils import make_smplx
    from hmr4d.utils.vis.renderer import Renderer
    from hmr4d.utils.video_io_utils import get_video_reader,get_writer
    folder=args.run_dir/args.player
    result=torch.load(folder/'hmr4d_results.pt',map_location='cpu')
    model=make_smplx('supermotion').cuda().eval()
    faces=np.asarray(model.faces);metrics['vertex_count']=int(model.bm.v_template.shape[0]);metrics['face_count']=len(faces)
    allverts={};alljoints={}
    for space in ['incam','global']:
        params=result['smpl_params_'+space];verts=[];joints=[]
        objdir=folder/f'obj_{space}';objdir.mkdir(exist_ok=True)
        for i in range(len(params['body_pose'])):
            mesh=model(**{k:v[i:i+1].cuda() for k,v in params.items()})
            v=mesh.vertices[0].cpu().numpy();j=mesh.joints[0].cpu().numpy();verts.append(v);joints.append(j)
            with (objdir/f'frame_{i+args.original_start:04d}.obj').open('w') as f:
                f.write(f'# GVHMR full SMPL-X; {space}; NON_CALIBRATED unless intrinsics provenance states measured\n')
                np.savetxt(f,v,fmt='v %.7f %.7f %.7f');np.savetxt(f,faces+1,fmt='f %d %d %d')
        allverts[space]=np.stack(verts);alljoints[space]=np.stack(joints)
    np.savez_compressed(folder/'meshes_smplx.npz',vertices_incam=allverts['incam'],vertices_global=allverts['global'],joints_incam=alljoints['incam'],joints_global=alljoints['global'],faces=faces,K_fullimg=result['K_fullimg'].numpy())
    from hmr4d.utils.video_io_utils import get_video_lwh
    n,w,h=get_video_lwh(args.video);renderer=Renderer(w,h,faces=faces,K=result['K_fullimg'][0].cuda())
    reader=get_video_reader(args.video);writer=get_writer(str(folder/'mesh_overlay.mp4'),fps=30,crf=17)
    calibration=json.loads((folder/'intrinsics_used.json').read_text())
    status='CALIBRATED_INPUT_K' if calibration['calibrated_experiment'] else 'NON_CALIBRATED'
    color=[.9,.35,.15] if args.player=='near' else [.1,.65,.95]
    kp=torch.load(folder/'preprocess/vitpose.pt').numpy()
    # Use the official COCO regressor for comparable reprojection residuals.
    small=make_smplx('supermotion_coco17').cuda().eval()
    projected=[];residuals=[]
    for i,frame in enumerate(reader):
        params={k:v[i:i+1].cuda() for k,v in result['smpl_params_incam'].items()}
        joints=small(**params)[0]
        hom=joints @ result['K_fullimg'][i].cuda().T
        uv=(hom[:,:2]/hom[:,2:]).cpu().numpy();projected.append(uv)
        residual=np.linalg.norm(uv-kp[i,:,:2],axis=-1);residuals.append(residual)
        overlay=renderer.render_mesh(torch.from_numpy(allverts['incam'][i]).cuda(),frame,colors=color)
        for j in range(17):
            if kp[i,j,2]>.5:
                a=tuple(np.rint(kp[i,j,:2]).astype(int));b=tuple(np.rint(uv[j]).astype(int))
                cv2.circle(overlay,a,3,(0,255,0),-1);cv2.circle(overlay,b,2,(255,0,255),-1);cv2.line(overlay,a,b,(255,255,0),1)
        cv2.putText(overlay,f'{args.player} SMPL-X | {status} | frame {i+args.original_start}',(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
        writer.write_frame(overlay)
        if i in [0,2,n//2,n-1]: cv2.imwrite(str(folder/f'reprojection_{i:04d}.jpg'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
    writer.close();reader.close()
    projected=np.stack(projected);residuals=np.stack(residuals);visible=kp[:,:,2]>.5
    params=result['smpl_params_incam'];betas=params['betas'].numpy();transl=params['transl'].numpy()
    report={'frame_count':n,'body_pose_finite':bool(np.isfinite(params['body_pose'].numpy()).all()),'betas_temporal_std_max':float(betas.std(0).max()),'betas_range_max':float(np.ptp(betas,axis=0).max()),'betas_note':'official network averages shape over sequence at inference','root_step_m_median_max':np.percentile(np.linalg.norm(np.diff(transl,axis=0),axis=-1),[50,100]).tolist(),'reprojection_vs_ViTPose_not_ground_truth':{'visible_joint_count':int(visible.sum()),'mean_px':float(residuals[visible].mean()),'median_px':float(np.median(residuals[visible])),'p95_px':float(np.percentile(residuals[visible],95))},'coordinate_frame':'incam: camera origin, x right, y down, z forward; global: per-track gravity/heading origin, NOT court coordinates','hand_face_note':'GVHMR estimates body pose/shape/root; detailed hands and facial motion use body-model defaults'}
    np.savez_compressed(folder/'reprojection.npz',projected_coco17=projected,vitpose=kp,residuals_px=residuals)
    dump(folder/'quality_metrics.json',report);metrics.update(report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['track','pose','features','predict','export'],required=True);p.add_argument('--video',required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--player',choices=['near','far'],default='near');p.add_argument('--prior',default='../inputs/prior_bbox_and_blur.csv');p.add_argument('--original-start',type=int,default=368);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--intrinsics');args=p.parse_args()
    args.video=str(Path(args.video).resolve());args.run_dir=args.run_dir.resolve();args.run_dir.mkdir(parents=True,exist_ok=True)
    metrics={'stage':args.stage,'player':args.player,'batch_size':args.batch_size,'img_ds':1.0,'video':args.video,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'status':'running'}
    start=time.perf_counter()
    try:
        torch.cuda.init();torch.cuda.reset_peak_memory_stats();metrics['gpu']=torch.cuda.get_device_name();metrics['free_total_before']=torch.cuda.mem_get_info()
        if args.stage=='track': track(args,metrics)
        elif args.stage in ['pose','features']: preprocess(args,metrics)
        elif args.stage=='predict': predict(args,metrics)
        else: export(args,metrics)
        torch.cuda.synchronize();metrics['status']='success'
    except Exception as e:
        metrics['status']='OOM' if isinstance(e,torch.cuda.OutOfMemoryError) else 'error';metrics['error']=repr(e);metrics['traceback']=traceback.format_exc();raise
    finally:
        metrics['elapsed_seconds']=time.perf_counter()-start
        if torch.cuda.is_initialized():
            metrics['peak_allocated_bytes']=torch.cuda.max_memory_allocated();metrics['peak_reserved_bytes']=torch.cuda.max_memory_reserved();metrics['free_total_after']=torch.cuda.mem_get_info()
        dump(args.run_dir/f'metrics_{args.player}_{args.stage}.json',metrics)
        print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__': main()
