"""Read existing depth; quantify local contrast; never mutate model or source data."""
import csv, hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RALLY=ROOT/'data/real_rally_001'
OUT=ROOT/'outputs/shuttle_diagnostic_20261016'
START,COUNT,R=187,32,24
FRAMES=np.arange(START,START+COUNT)
plt.rcParams.update({'font.size':9,'figure.dpi':140})

def read_rows():
    return {int(r['Frame']):r for r in csv.DictReader((RALLY/'trajectory.csv').open(encoding='utf-8-sig'))}

def dump(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def local(depth,x,y):
    h,w=depth.shape; x,y=int(round(x)),int(round(y))
    x0,x1=max(0,x-R),min(w,x+R+1);y0,y1=max(0,y-R),min(h,y+R+1)
    z=depth[y0:y1,x0:x1].astype(np.float64)
    yy,xx=np.mgrid[y0:y1,x0:x1];xx=xx-x;yy=yy-y
    rad=np.hypot(xx,yy); ring=(rad>=12)&(rad<=24);small=(rad>=8)&(rad<=16)
    a=np.stack([np.ones_like(xx),xx,yy],axis=-1)
    ar=a[ring];zr=z[ring];weights=np.ones_like(zr)
    for _ in range(5):
        coef=np.linalg.lstsq(ar*weights[:,None]**.5,zr*weights**.5,rcond=None)[0]
        residual=zr-ar@coef;mad=1.4826*np.median(np.abs(residual-np.median(residual)))
        weights=np.minimum(1.,1.345*max(mad,1e-6)/np.maximum(np.abs(residual),1e-9))
    plane=a@coef;res=z-plane
    center=float(depth[y,x]); disc=float(np.median(z[rad<=2]))
    bg=float(np.median(z[ring])); centerres=center-float(coef[0]);sigma=float(1.4826*np.median(np.abs(res[ring]-np.median(res[ring]))))
    near=(rad>=5)&(rad<=9)
    qa=np.stack([np.ones_like(xx),xx,yy,xx**2,xx*yy,yy**2],axis=-1)
    qc=np.linalg.lstsq(qa[near],z[near],rcond=None)[0]
    stats=dict(center_m=center,disk_r2_m=disc,bg_ring12_24_m=bg,bg_ring8_16_m=float(np.median(z[small])),
               bg_ring5_9_m=float(np.median(z[near])),center_minus_ring5_9_m=center-float(np.median(z[near])),
               bg_quadratic5_9_at_center_m=float(qc[0]),center_minus_quadratic5_9_m=center-float(qc[0]),
               center_minus_ring_m=center-bg,center_minus_ring8_16_m=center-float(np.median(z[small])),
               bg_plane_at_center_m=float(coef[0]),center_minus_plane_m=centerres,
               disk_minus_plane_m=float(np.median(res[rad<=2])),background_residual_mad_m=sigma,
               abs_center_residual_bg_percentile=float(np.mean(np.abs(res[ring])<=abs(centerres))*100),
               plane_slope_x_m_per_px=float(coef[1]),plane_slope_y_m_per_px=float(coef[2]))
    return stats,(z,plane,res,xx,yy,ring)

def summary(rows):
    result={'n':len(rows)}
    for key in ['center_m','center_minus_ring_m','center_minus_ring8_16_m','center_minus_ring5_9_m','center_minus_quadratic5_9_m','center_minus_plane_m','disk_minus_plane_m','background_residual_mad_m','abs_center_residual_bg_percentile']:
        v=np.array([r[key] for r in rows]);result[key]=dict(mean=float(v.mean()),median=float(np.median(v)),min=float(v.min()),max=float(v.max()),median_abs=float(np.median(abs(v))),p90_abs=float(np.percentile(abs(v),90)))
    result['fractions_abs_plane_residual_below_m']={str(t):float(np.mean(np.abs([r['center_minus_plane_m'] for r in rows])<t)) for t in [.01,.02,.05,.1]}
    return result

def figures(rgb,depths,points,label):
    sample=[5,9,17,25,29,30]
    fig,axs=plt.subplots(len(sample),4,figsize=(14,16),layout='constrained')
    for row,i in enumerate(sample):
        f=START+i;x,y=points[i];s,parts=local(depths[i],x,y);z,plane,res,xx,yy,ring=parts
        crop=rgb[i,y-R:y+R+1,x-R:x+R+1]
        ax=axs[row,0];ax.imshow(crop,extent=[-24,24,24,-24]);ax.plot(0,0,'r+',ms=8);ax.add_patch(plt.Circle((0,0),12,fill=False,color='cyan',lw=.7));ax.set_title(f'f{f}: RGB, point=({x},{y})')
        im=axs[row,1].imshow(z,cmap='viridis');axs[row,1].plot(R,R,'r+',ms=7);axs[row,1].set_title(f'Raw depth ({label}); center {s["center_m"]:.3f} m');fig.colorbar(im,ax=axs[row,1],shrink=.75,label='m')
        limit=max(float(np.percentile(abs(res),98)),.005)
        im=axs[row,2].imshow(res,cmap='coolwarm',vmin=-limit,vmax=limit);axs[row,2].plot(R,R,'k+',ms=7);axs[row,2].set_title(f'Depth - local background plane\ncenter {s["center_minus_plane_m"]*1000:+.1f} mm');fig.colorbar(im,ax=axs[row,2],shrink=.75,label='m')
        ax=axs[row,3];ax.plot(xx[R],z[R],label='depth row');ax.plot(xx[R],plane[R],'--',label='background plane');ax.axvline(0,color='r',lw=.7);ax.set_title('Horizontal profile through CSV point');ax.set_xlabel('x offset (source pixels)');ax.set_ylabel('m');ax.legend(fontsize=7)
        for ax in axs[row,:3]: ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Shuttle coordinate vs nearby estimated background (not ground truth)',fontsize=13)
    fig.savefig(OUT/f'local_depth_{label}.png');plt.close(fig)

def prepare():
    rows=read_rows();cap=cv2.VideoCapture(str(RALLY/'video.mp4'));rgb=[]
    for f in range(START+COUNT):
        ok,bgr=cap.read();assert ok
        if f>=START:rgb.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release();rgb=np.stack(rgb)
    points=np.array([[int(float(rows[int(f)]['X'])),int(float(rows[int(f)]['Y']))] for f in FRAMES])
    assert all(int(rows[int(f)]['Visibility'])>0 for f in FRAMES)
    assert np.allclose([float(rows[int(f)]['Time']) for f in FRAMES],FRAMES/30)
    print('Loading existing full-video NPZ (no inference)',flush=True)
    source=ROOT/'outputs/real_rally_001/depths.npz'
    with np.load(source,allow_pickle=False) as data:
        depths=data['depths'];ids=data['frame_indices'];fps=float(data['fps']);ts=data['timestamps_seconds']
        assert depths.shape==(517,720,1280) and fps==30 and np.array_equal(ids,np.arange(517))
        assert np.allclose(ts,ids/fps)
        baseline=depths[FRAMES].copy()
        full_stats=[]
        for slot,f in enumerate(ids):
            r=rows[int(f)];x,y=float(r['X']),float(r['Y'])
            if int(float(r['Visibility']))<=0 or not (R<=x<1280-R and R<=y<720-R): continue
            s,_=local(depths[slot],x,y);full_stats.append(dict(frame=int(f),time_seconds=float(ts[slot]),x=x,y=y,**s))
    del depths
    write_csv(OUT/'existing392_all_valid_points.csv',full_stats)
    selected_stats=[]
    for i,f in enumerate(FRAMES):
        s,_=local(baseline[i],*points[i]);selected_stats.append(dict(frame=int(f),x=int(points[i,0]),y=int(points[i,1]),**s))
    write_csv(OUT/'selected32_existing392.csv',selected_stats)
    np.savez_compressed(OUT/'selected32_inputs_baseline.npz',rgb=rgb,depths392_full_context=baseline,frame_indices=FRAMES,xy=points,fps=30.)
    dump('alignment_and_selection.json',dict(source_video=str(RALLY/'video.mp4'),trajectory=str(RALLY/'trajectory.csv'),existing_depths=str(source),npz_frame_indices='0..516',csv_frame_indices='0..516',alignment='exact frame ID and time; x=column, y=row; original 1280x720',start_frame=START,end_frame=START+COUNT-1,count=COUNT,fps=30.,selection='RGB visibility and high contrast, chosen before inspecting depth; all 32 visible flags >0',coordinate_caveat='CSV point used as shuttle-head/center proxy; no manual subpixel relabeling; blur and target shape can shift physical head location',full_valid_points_analyzed=len(full_stats),background_method='robust Huber plane on annulus radius 12..24 original pixels, 5 IRLS fits; ring-median 8..16 and 12..24 as sensitivity checks',roi_radius=R,existing_full_context=True))
    dump('baseline_summary.json',{'selected32':summary(selected_stats),'all_valid_points':summary(full_stats)})
    # Unobscured full contact sheet to inspect every selected frame.
    fig,axs=plt.subplots(4,8,figsize=(16,9),layout='constrained')
    for i,ax in enumerate(axs.flat):
        x,y=points[i];ax.imshow(rgb[i,y-R:y+R+1,x-R:x+R+1],interpolation='nearest',extent=[-24,24,24,-24]);ax.plot([-8,-4],[0,0],'r-',lw=1);ax.plot([0,0],[-8,-4],'r-',lw=1);ax.set_title(f'f{START+i} ({x},{y})',fontsize=8);ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Selected 32 frames, original RGB pixels; red ticks point toward CSV coordinate')
    fig.savefig(OUT/'selected32_rgb_contact.png');plt.close(fig)
    figures(rgb,baseline,points,'392_existing')
    # Resolution-only RGB evidence uses the official cubic resize geometry.
    rgb_sizes=[];size_stats=[]
    for i,frame in enumerate(rgb):
        x,y=points[i];gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        crop=gray[y-12:y+13,x-12:x+13];yy,xx=np.mgrid[-12:13,-12:13];rr=np.hypot(xx,yy)
        thresh=max(150,float(np.median(crop[rr>=8]))+50)
        count,labels,stats,centroids=cv2.connectedComponentsWithStats((crop>=thresh).astype(np.uint8))
        candidates=[j for j in range(1,count) if np.linalg.norm(centroids[j]-12)<=8 and stats[j,4]<200]
        if candidates:
            j=min(candidates,key=lambda j:np.linalg.norm(centroids[j]-12));ww,hh,area=map(int,stats[j,2:5])
            size_stats.append(dict(frame=START+i,bright_blob_width_px=ww,bright_blob_height_px=hh,bright_blob_area_px=area,width392=ww*700/1280,height392=hh*392/720,width518=ww*924/1280,height518=hh*518/720))
        rgb_sizes.append([frame,cv2.resize(cv2.resize(frame,(700,392),interpolation=cv2.INTER_CUBIC),(1280,720),interpolation=cv2.INTER_NEAREST),cv2.resize(cv2.resize(frame,(924,518),interpolation=cv2.INTER_CUBIC),(1280,720),interpolation=cv2.INTER_NEAREST)])
    write_csv(OUT/'bright_blob_size_estimates.csv',size_stats)
    fig,axs=plt.subplots(6,3,figsize=(10,15),layout='constrained')
    for ri,i in enumerate([5,9,17,25,29,30]):
        x,y=points[i]
        for c in range(3):
            axs[ri,c].imshow(rgb_sizes[i][c][y-16:y+17,x-16:x+17],interpolation='nearest');axs[ri,c].set_title(f'f{START+i}: '+['original RGB','700x392 input, enlarged','924x518 input, enlarged'][c]);axs[ri,c].axis('off')
    fig.savefig(OUT/'rgb_resolution_comparison.png');plt.close(fig)
    print(json.dumps({'selection':[START,START+COUNT-1],'summary':summary(selected_stats)}),flush=True)

def infer(size):
    # A marker prevents accidental repeated attempts, especially after an OOM.
    status=OUT/f'inference_{size}_status.json'
    if status.exists():raise RuntimeError(f'Attempt already recorded; refusing rerun: {status}')
    import time,traceback
    sys.path.insert(0,str(ROOT/'Video-Depth-Anything'))
    import torch
    from video_depth_anything.video_depth import VideoDepthAnything
    with np.load(OUT/'selected32_inputs_baseline.npz') as z:rgb=z['rgb'];ids=z['frame_indices']
    assert len(rgb)==32
    report=dict(status='started',input_size=size,precision='FP32',source_frames=ids.tolist(),attempt=1,infer_len=32,overlap=10,core_model_modified=False,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,temporal_context='isolated 32-frame clip, not full video')
    dump(status.name,report)
    torch.set_num_threads(4)
    try:
        model=VideoDepthAnything(encoder='vits',features=64,out_channels=[48,96,192,384],metric=True)
        model.load_state_dict(torch.load(ROOT/'Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth',map_location='cpu'),strict=True)
        model=model.cuda().eval();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
        depths,fps=model.infer_video_depth(rgb,30.,input_size=size,device='cuda',fp32=True)
        torch.cuda.synchronize();report['inference_seconds']=time.perf_counter()-t
        report['finite']=bool(np.isfinite(depths).all());report['shape']=list(depths.shape)
        if not report['finite']:raise RuntimeError('Non-finite depth output')
        np.savez_compressed(OUT/f'depths_{size}_clip32.npz',depths=depths,frame_indices=ids,fps=fps)
        report['status']='success'
    except Exception as error:
        report['status']='oom_stopped_no_retry' if isinstance(error,torch.cuda.OutOfMemoryError) or 'out of memory' in str(error).lower() else 'failed_stopped_no_retry'
        report['error']=str(error);report['traceback']=traceback.format_exc()
    finally:
        report['peak_allocated_bytes']=torch.cuda.max_memory_allocated();report['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        dump(status.name,report)
    print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='infer':infer(int(sys.argv[2]))
