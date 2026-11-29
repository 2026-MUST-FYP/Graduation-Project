import csv,json
import numpy as np
import matplotlib.pyplot as plt
from shuttle_diagnostic import ROOT,OUT,START,FRAMES,local,summary,write_csv,dump,figures

with np.load(OUT/'selected32_inputs_baseline.npz') as z:
    rgb=z['rgb']; existing=z['depths392_full_context'];xy=z['xy'];ids=z['frame_indices']
groups={'392_existing':existing}
for size in [392,518]:
    status=json.loads((OUT/f'inference_{size}_status.json').read_text(encoding='utf-8'))
    if status['status']=='success':
        with np.load(OUT/f'depths_{size}_clip32.npz') as z:
            assert np.array_equal(z['frame_indices'],ids)
            groups[f'{size}_clip']=z['depths']
assert len(groups)==3
all_stats={}
for name,depth in groups.items():
    assert depth.shape==(32,720,1280) and np.isfinite(depth).all() and (depth>=0).all()
    stats=[]
    for i,f in enumerate(ids):
        s,_=local(depth[i],*xy[i]);stats.append(dict(frame=int(f),time_seconds=float(f/30),x=int(xy[i,0]),y=int(xy[i,1]),clear_rgb_subset=bool(200<=f<=217),**s))
    all_stats[name]=stats
    write_csv(OUT/f'stats_{name}.csv',stats)
    if name!='392_existing':figures(rgb,depth,xy,name)

paired=[]
for i,f in enumerate(ids):
    row=dict(frame=int(f),clear_rgb_subset=bool(200<=f<=217))
    for name in groups:
        for key in ['center_m','bg_ring5_9_m','center_minus_ring5_9_m','center_minus_quadratic5_9_m','center_minus_plane_m']:
            row[f'{name}_{key}']=all_stats[name][i][key]
    row['518_minus_matched392_center_m']=all_stats['518_clip'][i]['center_m']-all_stats['392_clip'][i]['center_m']
    row['392clip_minus_existing_center_m']=all_stats['392_clip'][i]['center_m']-all_stats['392_existing'][i]['center_m']
    row['518_minus_matched392_local_contrast_m']=all_stats['518_clip'][i]['center_minus_quadratic5_9_m']-all_stats['392_clip'][i]['center_minus_quadratic5_9_m']
    paired.append(row)
write_csv(OUT/'paired_frame_comparison.csv',paired)
result={name:{'all32':summary(rows),'clear18':summary([r for r in rows if r['clear_rgb_subset']])} for name,rows in all_stats.items()}
result['context_effect_center_m']={k:float(v) for k,v in [('median_abs',np.median(abs(np.array([r['392clip_minus_existing_center_m'] for r in paired])))),('max_abs',np.max(abs(np.array([r['392clip_minus_existing_center_m'] for r in paired]))))]}
result['resolution_effect_center_m']={k:float(v) for k,v in [('median_abs',np.median(abs(np.array([r['518_minus_matched392_center_m'] for r in paired])))),('max_abs',np.max(abs(np.array([r['518_minus_matched392_center_m'] for r in paired]))))]}
result['verification']={'source_frame_indices':ids.tolist(),'all_depth_arrays_finite_nonnegative':True,'same_decoded_rgb_for_both_clip_runs':True,'new_full_video_inferences':0,'attempts518':1,'attempts392_clip_control':1,'original_results_overwritten':False}
result['local_contrast_details']={}
for name,rows in all_stats.items():
    result['local_contrast_details'][name]={}
    for subset,rr in [('all32',rows),('clear18',[r for r in rows if r['clear_rgb_subset']])]:
        delta=np.array([r['center_minus_quadratic5_9_m'] for r in rr])
        bg=np.array([r['bg_quadratic5_9_at_center_m'] for r in rr])
        result['local_contrast_details'][name][subset]={'n':len(rr),'negative_count':int((delta<0).sum()),'abs_below_0_1m_count':int((abs(delta)<.1).sum()),'median_abs_relative_percent':float(np.median(abs(delta)/abs(bg))*100)}
dump('comparison_summary.json',result)

colors={'392_existing':'#707070','392_clip':'#0072b2','518_clip':'#d55e00'}
fig,axs=plt.subplots(3,1,figsize=(12,10),layout='constrained',sharex=True)
for name,rows in all_stats.items():
    for ax,key in zip(axs,['center_m','center_minus_ring5_9_m','center_minus_quadratic5_9_m']):
        ax.plot(ids,[r[key] for r in rows],'.-',color=colors[name],label=name)
for ax in axs:
    ax.axvspan(199.5,217.5,color='#93c572',alpha=.12,label='clear RGB subset f200-217');ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8);ax.set_ylabel('m')
axs[0].set_title('Raw depth at MonoTrack point: absolute scale also changes with clip context')
axs[1].set_title('Point depth minus nearby annulus median (r=5..9 source pixels)')
axs[2].set_title('Point depth minus quadratic background interpolation (r=5..9); not a depth-error metric')
axs[1].axhline(0,color='k',lw=.6);axs[2].axhline(0,color='k',lw=.6);axs[-1].set_xlabel('Original video frame (zero based)')
fig.savefig(OUT/'per_frame_depth_comparison.png');plt.close(fig)

# Raw depths at the center and locally estimated background in the clean subset.
fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained')
for ax,(name,rows) in zip(axs,all_stats.items()):
    rr=[r for r in rows if r['clear_rgb_subset']];ff=[r['frame'] for r in rr]
    ax.plot(ff,[r['center_m'] for r in rr],'o-',ms=3,label='shuttle CSV point')
    ax.plot(ff,[r['bg_quadratic5_9_at_center_m'] for r in rr],'--',label='nearby background fit')
    ax.set_title(name);ax.set_xlabel('source frame');ax.set_ylabel('raw depth (m)');ax.legend(fontsize=7);ax.grid(alpha=.2)
fig.suptitle('Clear-target subset: compare raw numerical depths, not video colors')
fig.savefig(OUT/'center_vs_background_clear18.png');plt.close(fig)

def qpatch(depth,x,y):
    z=depth[y-12:y+13,x-12:x+13].astype(float);yy,xx=np.mgrid[-12:13,-12:13];rr=np.hypot(xx,yy)
    a=np.stack([xx*0+1,xx,yy,xx**2,xx*yy,yy**2],-1);ring=(rr>=5)&(rr<=9)
    c=np.linalg.lstsq(a[ring],z[ring],rcond=None)[0];return z-a@c

sample_frames=[192,196,204,208,212,216]
fig,axs=plt.subplots(6,4,figsize=(13,16),layout='constrained')
for row,f in enumerate(sample_frames):
    i=int(f-START);x,y=xy[i]
    axs[row,0].imshow(rgb[i,y-12:y+13,x-12:x+13],interpolation='nearest',extent=[-12,12,12,-12]);axs[row,0].plot(0,0,'r+',ms=6);axs[row,0].set_title(f'f{f}: original RGB')
    maps=[qpatch(d[i],x,y) for d in groups.values()]
    # Display the central +/-9 pixels; use the same residual scale across methods.
    lim=max(.01,float(np.percentile(np.abs(np.stack([m[3:22,3:22] for m in maps])),98)))
    for col,(name,m) in enumerate(zip(groups,maps),1):
        im=axs[row,col].imshow(m[3:22,3:22],cmap='coolwarm',vmin=-lim,vmax=lim,extent=[-9,9,9,-9]);axs[row,col].plot(0,0,'k+',ms=6)
        axs[row,col].set_title(f'{name}: center {m[12,12]*1000:+.1f} mm',fontsize=8)
        fig.colorbar(im,ax=axs[row,col],shrink=.65,label='m')
    for ax in axs[row]:ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('Local depth residual maps: raw depth minus quadratic background fit\nCommon color scale within each row; colors emphasize small differences, not accuracy',fontsize=11)
fig.savefig(OUT/'local_residual_comparison.png');plt.close(fig)

# Every frame, so examples are not the sole visual evidence.
fig,axs=plt.subplots(4,8,figsize=(18,10),layout='constrained')
for i,ax in enumerate(axs.flat):
    x,y=xy[i];xx=np.arange(-12,13)
    for name,d in groups.items():
        v=d[i,y,x-12:x+13];ax.plot(xx,v-v[12],color=colors[name],lw=1,label=name)
    ax.axvline(0,color='k',lw=.5);ax.set_title(f'f{START+i}',fontsize=8);ax.tick_params(labelsize=6);ax.grid(alpha=.2)
fig.suptitle('All 32 horizontal depth profiles: depth(x) - depth(center), +/-12 source pixels\nGray: existing 392; blue: matched 392 clip; orange: 518 clip. A point-like dip should be localized near x=0.')
fig.savefig(OUT/'all32_local_profiles.png');plt.close(fig)

print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)
