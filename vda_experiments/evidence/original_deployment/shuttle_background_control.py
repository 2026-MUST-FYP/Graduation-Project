"""RGB-only matched no-shuttle control selection and existing-depth comparison."""
import csv
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shuttle_diagnostic import local

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/shuttle_diagnostic_20261016'
OUT=ROOT/'outputs/shuttle_background_control_20261016'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'figure.dpi':140})

with np.load(SOURCE/'selected32_inputs_baseline.npz',allow_pickle=False) as z:
    RGB=z['rgb'];XY=z['xy'];IDS=z['frame_indices']
assert RGB.shape==(32,720,1280,3) and np.array_equal(IDS,np.arange(187,219))
RR=np.hypot(*np.mgrid[-24:25,-24:25]);RING=(RR>=15)&(RR<=24);CORE=RR<=7

def patch_features(frame,x,y):
    patch=frame[y-24:y+25,x-24:x+25]
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    grad=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)**2+cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)**2
    colors=np.median(patch[RING],axis=0)
    med=float(np.median(gray[RING]));texture=float(np.median(abs(gray[RING].astype(float)-med)))
    edge=float(np.median(np.sqrt(grad[RING])))
    bright=float(np.mean(gray[CORE]>max(165,med+55)))
    return dict(rgb_med=colors,gray_med=med,texture=texture,edge=edge,bright_core_fraction=bright)

def candidate_score(base,other,dx,dy):
    return (float(np.linalg.norm(base['rgb_med']-other['rgb_med']))/80+
            abs(base['texture']-other['texture'])/30+
            abs(base['edge']-other['edge'])/90+
            .15*abs(dy)/80+.08*abs(abs(dx)-75)/75)

def select_controls():
    rows=[]
    for i,f in enumerate(IDS):
        frame=RGB[i];bx,by=map(int,XY[i]);base=patch_features(frame,bx,by)
        candidates=[]
        for dx in [-128,-112,-96,-80,-64,0,64,80,96,112,128]:
            for dy in [-96,-64,-32,-16,0,16,32,64,96]:
                if np.hypot(dx,dy)<64:continue
                x=bx+dx;y=by+dy
                if not (25<=x<1255 and 25<=y<695):continue
                feat=patch_features(frame,x,y)
                # Reject another compact bright object at the control center.
                if feat['bright_core_fraction']>.07:continue
                score=candidate_score(base,feat,dx,dy)
                candidates.append((score,x,y,dx,dy,feat))
        if not candidates:raise RuntimeError(f'No RGB-only clean control at f{f}')
        chosen=[]
        for item in sorted(candidates,key=lambda item:item[0]):
            if all(np.hypot(item[1]-other[1],item[2]-other[2])>=70 for other in chosen):
                chosen.append(item)
            if len(chosen)==2:break
        assert len(chosen)==2
        for rank,(score,x,y,dx,dy,feat) in enumerate(chosen,1):
            rows.append(dict(frame=int(f),rank=rank,side='left' if dx<0 else 'right' if dx>0 else 'vertical',ball_x=bx,ball_y=by,
                             control_x=x,control_y=y,dx=dx,dy=dy,match_score=score,
                             ball_ring_gray_median=base['gray_med'],control_ring_gray_median=feat['gray_med'],
                             ball_ring_texture=base['texture'],control_ring_texture=feat['texture'],
                             ball_ring_edge=base['edge'],control_ring_edge=feat['edge'],
                             control_bright_core_fraction=feat['bright_core_fraction'],
                             rgb_visual_review='pending'))
    return rows

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plot_contact(rows):
    # Per frame: the actual shuttle and two same-frame no-shuttle candidate patches.
    fig,axes=plt.subplots(8,12,figsize=(21,15),layout='constrained')
    for i,f in enumerate(IDS):
        item=rows[2*i:2*i+2];bx,by=map(int,XY[i]);centers=[(bx,by),(item[0]['control_x'],item[0]['control_y']),(item[1]['control_x'],item[1]['control_y'])]
        for j,(x,y) in enumerate(centers):
            ax=axes[i//4,i%4*3+j]
            ax.imshow(RGB[i,y-24:y+25,x-24:x+25],interpolation='nearest')
            ax.plot(24,24,'r+' if j==0 else 'c+',ms=6)
            ax.set_title(f'f{f} '+['ball','ctrl 1','ctrl 2'][j],fontsize=8)
            ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('RGB-only selection: center = shuttle proxy; two nearby no-shuttle candidates per frame',fontsize=13)
    fig.savefig(OUT/'control_rgb_contact.png');plt.close(fig)

def prepare():
    rows=select_controls()
    # Manual inspection of control_rgb_contact.png: f187 rank 1 has an ambiguous
    # white object; use rank 2 instead. All selected primary patches show no shuttle.
    for row in rows:
        row['rgb_visual_review']='ambiguous_white_object_excluded' if row['frame']==187 and row['rank']==1 else 'no_shuttle_visible_in_patch'
        row['primary']=row['rank']==(2 if row['frame']==187 else 1)
        row['strict_rgb_match']=bool(row['primary'] and row['match_score']<=.35 and
                                     abs(row['control_ring_gray_median']-row['ball_ring_gray_median'])<=5)
    write_csv(OUT/'control_points.csv',rows);plot_contact(rows)
    info={'source_frames':IDS.tolist(),'selection_input':'decoded original RGB only; no depth values used',
          'candidate_offsets_x_pixels':[-128,-112,-96,-80,-64,0,64,80,96,112,128], 'candidate_offsets_y_pixels':[-96,-64,-32,-16,0,16,32,64,96],
          'two_controls_per_frame':'top two RGB matches, each at least 64 px from shuttle coordinate and 70 px from each other',
          'rgb_features':'outer annulus r15..24 median RGB, grayscale MAD texture and Sobel edge, position penalty; reject compact bright center >7% of r<=7 pixels',
          'visual_review':'Inspected contact sheet. f187 rank1 ambiguous white object excluded; rank2 used. Selected primary patches show no shuttle.',
          'primary_policy':'rank1 except f187 rank2; strict RGB match additionally requires score <=0.35 and outer-ring grayscale median difference <=5, no depth-based filtering',
          'method_warning':'trajectory CSV point may not be exact visible shuttle head; visual review establishes absence only in the displayed local crop'}
    (OUT/'selection_protocol.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Wrote RGB candidate controls and contact sheet',len(rows))

def numbers(v):
    a=np.asarray(v,dtype=float)
    med=float(np.median(a));mad=float(1.4826*np.median(abs(a-med)))
    return dict(n=len(a),mean_m=float(a.mean()),median_m=med,std_m=float(a.std(ddof=1)) if len(a)>1 else 0.,
                robust_mad_m=mad,q25_m=float(np.percentile(a,25)),q75_m=float(np.percentile(a,75)),
                min_m=float(a.min()),max_m=float(a.max()),negative_count=int((a<0).sum()),
                negative_fraction=float((a<0).mean()),median_abs_m=float(np.median(abs(a))),
                p90_abs_m=float(np.percentile(abs(a),90)))

def qpatch(depth,x,y):
    z=depth[y-12:y+13,x-12:x+13].astype(float)
    yy,xx=np.mgrid[-12:13,-12:13];rad=np.hypot(xx,yy);ring=(rad>=5)&(rad<=9)
    a=np.stack([xx*0+1,xx,yy,xx**2,xx*yy,yy**2],axis=-1)
    coef=np.linalg.lstsq(a[ring],z[ring],rcond=None)[0]
    return z-a@coef

def analyze():
    with (OUT/'control_points.csv').open(encoding='utf-8-sig',newline='') as fh:
        controls=list(csv.DictReader(fh))
    assert len(controls)==64
    assert all(controls[2*i]['frame']==controls[2*i+1]['frame']==str(IDS[i]) for i in range(32))
    for row in controls:
        for col in ['frame','rank','ball_x','ball_y','control_x','control_y','dx','dy']:
            row[col]=int(row[col])
        for col in ['match_score','ball_ring_gray_median','control_ring_gray_median','ball_ring_texture','control_ring_texture','ball_ring_edge','control_ring_edge','control_bright_core_fraction']:
            row[col]=float(row[col])
        row['primary']=row['primary']=='True';row['strict_rgb_match']=row['strict_rgb_match']=='True'
    assert sum(r['primary'] for r in controls)==32
    all_rows=[];paired=[];maps={};summary={}
    for size in [392,518]:
        with np.load(SOURCE/f'depths_{size}_clip32.npz',allow_pickle=False) as z:
            depth=z['depths'];assert depth.shape==(32,720,1280) and np.array_equal(z['frame_indices'],IDS)
            assert np.isfinite(depth).all() and (depth>=0).all()
            for i,f in enumerate(IDS):
                bx,by=map(int,XY[i]);b,_=local(depth[i],bx,by)
                control_rows=[]
                for cr in controls[2*i:2*i+2]:
                    c,_=local(depth[i],cr['control_x'],cr['control_y'])
                    row=dict(size=size,frame=int(f),group='control',rank=cr['rank'],primary=cr['primary'],
                             clear18=bool(200<=f<=217),strict_rgb_match=cr['strict_rgb_match'],
                             x=cr['control_x'],y=cr['control_y'],match_score=cr['match_score'],
                             rgb_review=cr['rgb_visual_review'],gray_median_difference=cr['control_ring_gray_median']-cr['ball_ring_gray_median'],
                             center_m=c['center_m'],background_quadratic_m=c['bg_quadratic5_9_at_center_m'],
                             residual_quadratic_m=c['center_minus_quadratic5_9_m'],
                             residual_disk2_quadratic_m=c['disk_r2_m']-c['bg_quadratic5_9_at_center_m'],
                             residual_ring5_9_m=c['center_minus_ring5_9_m'],residual_plane12_24_m=c['center_minus_plane_m'])
                    all_rows.append(row);control_rows.append(row)
                primary=next(r for r in control_rows if r['primary'])
                ballrow=dict(size=size,frame=int(f),group='ball',rank=0,primary=True,clear18=bool(200<=f<=217),
                             strict_rgb_match=primary['strict_rgb_match'],x=bx,y=by,match_score=primary['match_score'],
                             rgb_review='visible_shuttle_coordinate_proxy',gray_median_difference=0.,
                             center_m=b['center_m'],background_quadratic_m=b['bg_quadratic5_9_at_center_m'],
                             residual_quadratic_m=b['center_minus_quadratic5_9_m'],
                             residual_disk2_quadratic_m=b['disk_r2_m']-b['bg_quadratic5_9_at_center_m'],
                             residual_ring5_9_m=b['center_minus_ring5_9_m'],residual_plane12_24_m=b['center_minus_plane_m'])
                all_rows.append(ballrow)
                paired.append(dict(size=size,frame=int(f),clear18=bool(200<=f<=217),strict_rgb_match=primary['strict_rgb_match'],
                                   ball_residual_m=ballrow['residual_quadratic_m'],control_residual_m=primary['residual_quadratic_m'],
                                   ball_minus_control_abs_m=abs(ballrow['residual_quadratic_m'])-abs(primary['residual_quadratic_m']),
                                   ball_more_negative=bool(ballrow['residual_quadratic_m']<primary['residual_quadratic_m']),
                                   ball_abs_exceeds_both_controls=bool(abs(ballrow['residual_quadratic_m'])>max(abs(r['residual_quadratic_m']) for r in control_rows)),
                                   ball_ring5_9_m=ballrow['residual_ring5_9_m'],control_ring5_9_m=primary['residual_ring5_9_m'],
                                   ball_disk2_quadratic_m=ballrow['residual_disk2_quadratic_m'],control_disk2_quadratic_m=primary['residual_disk2_quadratic_m'],
                                   ball_plane12_24_m=ballrow['residual_plane12_24_m'],control_plane12_24_m=primary['residual_plane12_24_m']))
                if int(f) in [200,204,208,212,216]:
                    maps[(size,int(f))]=(qpatch(depth[i],bx,by),qpatch(depth[i],primary['x'],primary['y']))
        print('Read existing depth',size,flush=True)
    write_csv(OUT/'residuals_all_points.csv',all_rows)
    write_csv(OUT/'paired_frame_residuals.csv',paired)
    statsrows=[]
    subsets={'all32':lambda r:True,'clear18':lambda r:r['clear18'],
             'strict_clear_rgb':lambda r:r['clear18'] and r['strict_rgb_match']}
    for size in [392,518]:
        summary[str(size)]={}
        for subset_name,condition in subsets.items():
            collection={g:[r for r in all_rows if r['size']==size and r['group']==g and condition(r) and (g=='ball' or r['primary'])]
                        for g in ['ball','control']}
            assert len(collection['ball'])==len(collection['control'])
            entry={g:numbers([r['residual_quadratic_m'] for r in rows]) for g,rows in collection.items()}
            pp=[r for r in paired if r['size']==size and condition(r)]
            entry['paired_abs_excess']=numbers([r['ball_minus_control_abs_m'] for r in pp])
            entry['paired_ball_abs_gt_control_count']=sum(r['ball_minus_control_abs_m']>0 for r in pp)
            entry['paired_ball_more_negative_count']=sum(r['ball_more_negative'] for r in pp)
            entry['ball_abs_exceeds_both_controls_count']=sum(r['ball_abs_exceeds_both_controls'] for r in pp)
            for g,rows in collection.items():
                entry[g]['ring5_9_median_abs_m']=float(np.median([abs(r['residual_ring5_9_m']) for r in rows]))
                entry[g]['disk2_quadratic_median_abs_m']=float(np.median([abs(r['residual_disk2_quadratic_m']) for r in rows]))
                entry[g]['disk2_quadratic_negative_count']=int(sum(r['residual_disk2_quadratic_m']<0 for r in rows))
                entry[g]['plane12_24_median_abs_m']=float(np.median([abs(r['residual_plane12_24_m']) for r in rows]))
                ordered=sorted(rows,key=lambda r:r['frame'])
                differences=[b['residual_quadratic_m']-a['residual_quadratic_m'] for a,b in zip(ordered[:-1],ordered[1:]) if b['frame']==a['frame']+1]
                entry[g]['consecutive_residual_step_mad_m']=numbers(differences)['robust_mad_m'] if len(differences)>1 else None
                statsrows.append(dict(size=size,subset=subset_name,group=g,**entry[g]))
            summary[str(size)][subset_name]=entry
    write_csv(OUT/'summary_statistics.csv',statsrows)
    summary['method']={'depth_source':'existing matched 32-frame FP32 clips only; original full-video NPZ not used',
                       'residual_definition':'depth at integer center minus quadratic background interpolation from source-pixel annulus radius 5..9',
                       'primary_control':'RGB-matched, visually no shuttle, rank1 except frame187 rank2',
                       'strict_subset':'clear18 AND primary control RGB score <=0.35 AND outer-ring grayscale median difference <=5; RGB-only selection',
                       'negative_sign':'model predicts center nearer than locally interpolated background',
                       'no_depth_ground_truth':True}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    bins=np.linspace(-1.3,1.3,60)
    for col,size in enumerate([392,518]):
        for group,color in [('ball','#d55e00'),('control','#0072b2')]:
            a=np.array([r['residual_quadratic_m'] for r in all_rows if r['size']==size and r['group']==group and r['primary'] and r['clear18']])
            axes[0,col].hist(a,bins=bins,density=True,alpha=.55,label=f'{group} n={len(a)}',color=color)
            av=np.sort(abs(a));axes[1,col].step(av,np.arange(1,len(av)+1)/len(av),where='post',label=group,color=color)
        axes[0,col].axvline(0,color='k',lw=.7);axes[0,col].set_title(f'{size}: signed local residual, clear18')
        axes[0,col].set_xlabel('center minus quadratic background (m)');axes[0,col].set_ylabel('density');axes[0,col].legend()
        axes[1,col].set_xlabel('absolute local residual (m)');axes[1,col].set_ylabel('empirical CDF');axes[1,col].grid(alpha=.2);axes[1,col].legend()
    fig.suptitle('Shuttle-coordinate response vs same-frame RGB-matched no-shuttle controls; predictions, not true depth')
    fig.savefig(OUT/'residual_distributions.png');plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True,layout='constrained')
    for ax,size in zip(axes,[392,518]):
        rr=sorted((r for r in paired if r['size']==size),key=lambda r:r['frame'])
        ff=np.array([r['frame'] for r in rr]);ball=np.array([r['ball_residual_m'] for r in rr]);ctrl=np.array([r['control_residual_m'] for r in rr])
        ax.plot(ff,ball,'o-',ms=3,color='#d55e00',label='shuttle coordinate')
        ax.plot(ff,ctrl,'o-',ms=3,color='#0072b2',label='matched control')
        ax.axhline(0,color='k',lw=.6);ax.axvspan(199.5,217.5,color='#a8d49a',alpha=.18)
        ax.set_title(f'{size}: paired frame residual');ax.set_ylabel('local residual (m)');ax.grid(alpha=.2);ax.legend(ncol=2)
    axes[-1].set_xlabel('original video frame (0 based)')
    fig.savefig(OUT/'paired_residual_timeseries.png');plt.close(fig)

    frames=[200,204,208,212,216]
    fig,axes=plt.subplots(5,6,figsize=(16,13),layout='constrained')
    for rownum,f in enumerate(frames):
        i=f-187;bx,by=map(int,XY[i]);pr=next(r for r in controls[2*i:2*i+2] if r['primary'])
        x,y=pr['control_x'],pr['control_y']
        images=[RGB[i,by-12:by+13,bx-12:bx+13],RGB[i,y-12:y+13,x-12:x+13]]
        for col,im in enumerate(images):
            axes[rownum,col].imshow(im,interpolation='nearest');axes[rownum,col].plot(12,12,'r+',ms=6)
            axes[rownum,col].set_title(f'f{f} '+['ball RGB','control RGB'][col],fontsize=8)
        residuals=[maps[(392,f)][0],maps[(392,f)][1],maps[(518,f)][0],maps[(518,f)][1]]
        lim=max(.03,float(np.percentile(abs(np.stack(residuals)),98)))
        for col,res in enumerate(residuals,2):
            im=axes[rownum,col].imshow(res,cmap='coolwarm',vmin=-lim,vmax=lim,interpolation='nearest')
            axes[rownum,col].plot(12,12,'k+',ms=6)
            label=['392 ball','392 control','518 ball','518 control'][col-2]
            axes[rownum,col].set_title(f'{label}: {res[12,12]:+.3f} m',fontsize=8)
        for ax in axes[rownum]:ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(im,ax=axes[rownum,2:],shrink=.55,label='residual m')
    fig.suptitle('Local quadratic-background residuals: identical color scale across depth maps in each row; scale differs by frame',fontsize=11)
    fig.savefig(OUT/'keyframe_residual_maps.png');plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    import sys
    if len(sys.argv)==2 and sys.argv[1]=='analyze':analyze()
    elif len(sys.argv)==1:prepare()
    else:raise SystemExit('Usage: shuttle_background_control.py [analyze]')
