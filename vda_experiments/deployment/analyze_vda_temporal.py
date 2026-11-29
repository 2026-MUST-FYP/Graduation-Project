"""Read-only temporal/context analysis of the three existing 32-frame VDA arrays."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/shuttle_diagnostic_20261016'
OUT = ROOT / 'outputs/vda_temporal_context_20261017'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ('392_existing', '392_clip', '518_clip')
COLORS = {'392_existing': '#666666', '392_clip': '#0072b2', '518_clip': '#d55e00'}
LABELS = {'392_existing': '392 full-video context', '392_clip': '392 isolated clip', '518_clip': '518 isolated clip'}
METRICS = ('center_m', 'bg_quadratic5_9_at_center_m', 'center_minus_quadratic5_9_m')
SHORT = {'center_m': 'shuttle pixel', 'bg_quadratic5_9_at_center_m': 'local fitted background',
         'center_minus_quadratic5_9_m': 'shuttle minus local background'}
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def describe(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                median_abs=float(np.median(abs(a))), p90_abs=float(np.percentile(abs(a), 90)),
                max_abs=float(np.max(abs(a))), std=float(a.std(ddof=1)) if len(a) > 1 else 0,
                min=float(a.min()), max=float(a.max()))


def static_rgb_mask(a, b):
    # Same fixed source-image pixel positions; filter obvious changing RGB content.
    return np.max(abs(a.astype(np.int16)-b.astype(np.int16)), axis=-1) <= 8


def annotate_windows(ax):
    ax.axvspan(199.5, 207.5, color='#cba9db', alpha=.13, label='full-video blend f200-207')
    ax.axvspan(210.5, 218.5, color='#80bcb3', alpha=.14, label='isolated-clip blend f211-218')
    ax.axvline(208, color='#8c509d', ls=':', lw=.8)
    ax.axvline(211, color='#2b8074', ls=':', lw=.8)


def main():
    with np.load(SOURCE / 'selected32_inputs_baseline.npz', allow_pickle=False) as z:
        rgb = z['rgb']; existing = z['depths392_full_context']; ids = z['frame_indices']; xy = z['xy']
    assert np.array_equal(ids, np.arange(187, 219)) and rgb.shape == (32, 720, 1280, 3)
    depths = {'392_existing': existing}
    for size in (392, 518):
        with np.load(SOURCE / f'depths_{size}_clip32.npz', allow_pickle=False) as z:
            assert np.array_equal(z['frame_indices'], ids) and float(z['fps']) == 30
            depths[f'{size}_clip'] = z['depths']
    stats = {name: read_csv(SOURCE / f'stats_{name}.csv') for name in NAMES}
    for name in NAMES:
        d = depths[name]
        assert d.shape == (32, 720, 1280) and np.isfinite(d).all() and (d >= 0).all()
        assert [int(row['frame']) for row in stats[name]] == ids.tolist()
        assert np.allclose([float(stats[name][i]['center_m']) for i in range(32)],
                           [d[i, y, x] for i, (x, y) in enumerate(xy)], atol=1e-6)

    sampled_rgb = rgb[:, ::8, ::8]
    sampled = {name: d[:, ::8, ::8].astype(np.float64) for name, d in depths.items()}
    frame_rows=[]; step_rows=[]; pair_rows=[]
    for i, frame in enumerate(ids):
        row={'frame': int(frame), 'time_s': float(frame/30), 'x': int(xy[i,0]), 'y': int(xy[i,1]),
             'clear_rgb_200_217': bool(200 <= frame <= 217),
             'full_video_blend_200_207': bool(200 <= frame <= 207),
             'clip_blend_211_218': bool(211 <= frame <= 218)}
        for name in NAMES:
            s = stats[name][i]
            for key in METRICS:
                row[f'{name}_{key}'] = float(s[key])
            sample = sampled[name][i]
            row[f'{name}_image_median_m'] = float(np.median(sample))
            row[f'{name}_image_p10_m'] = float(np.percentile(sample,10))
            row[f'{name}_image_p90_m'] = float(np.percentile(sample,90))
        frame_rows.append(row)

        if i > 0:
            step={'from_frame': int(ids[i-1]), 'to_frame': int(frame),
                  'full_video_blend_to': bool(200 <= frame <= 207),
                  'clip_blend_to': bool(211 <= frame <= 218)}
            stable_mask=static_rgb_mask(sampled_rgb[i-1],sampled_rgb[i])
            step['rgb_static_sampled_pixels']=int(stable_mask.sum())
            step['rgb_static_fraction']=float(stable_mask.mean())
            for name in NAMES:
                for key in METRICS:
                    step[f'{name}_delta_{key}']=frame_rows[i][f'{name}_{key}']-frame_rows[i-1][f'{name}_{key}']
                step[f'{name}_delta_image_median_m']=frame_rows[i][f'{name}_image_median_m']-frame_rows[i-1][f'{name}_image_median_m']
                changed=sampled[name][i]-sampled[name][i-1]
                step[f'{name}_static_pixel_median_abs_change_m']=float(np.median(abs(changed[stable_mask])))
                step[f'{name}_static_pixel_p90_abs_change_m']=float(np.percentile(abs(changed[stable_mask]),90))
            step_rows.append(step)

        pair={'frame': int(frame), 'time_s': float(frame/30)}
        for label, left, right in [('context', '392_clip', '392_existing'),
                                   ('resolution', '518_clip', '392_clip')]:
            for key in METRICS:
                pair[f'{label}_delta_{key}']=row[f'{left}_{key}']-row[f'{right}_{key}']
            delta=sampled[left][i]-sampled[right][i]
            pair[f'{label}_image_median_shift_m']=float(np.median(delta))
            pair[f'{label}_image_median_abs_change_m']=float(np.median(abs(delta)))
            pair[f'{label}_image_p90_abs_change_m']=float(np.percentile(abs(delta),90))
            pair[f'{label}_image_positive_fraction']=float(np.mean(delta>0))
            pair[f'{label}_center_after_global_shift_m']=pair[f'{label}_delta_center_m']-pair[f'{label}_image_median_shift_m']
            x=sampled[right][i].ravel();y=sampled[left][i].ravel()
            slope, intercept=np.polyfit(x,y,1)
            pair[f'{label}_image_affine_slope']=float(slope)
            pair[f'{label}_image_affine_intercept_m']=float(intercept)
            pair[f'{label}_image_pearson']=float(np.corrcoef(x,y)[0,1])
        pair_rows.append(pair)

    write_csv(OUT/'frame_metrics.csv',frame_rows)
    write_csv(OUT/'adjacent_changes.csv',step_rows)
    write_csv(OUT/'paired_context_differences.csv',pair_rows)
    summary={'alignment': {'frame_ids':ids.tolist(),'fps':30,'source_resolution':[1280,720],
                           'samples_per_image':int(sampled_rgb.shape[1]*sampled_rgb.shape[2]),
                           'sampling':'every eighth source pixel in both axes; same pixels across methods',
                           'local_background':'quadratic fit from original-pixel annulus radius 5..9; copied from prior validated stats CSV',
                           'static_rgb_rule':'max absolute R/G/B change <=8 on sampled source pixels'},
             'context_same_resolution':{},'resolution_same_context':{},'adjacent_change':{},
             'window_phase': {'full_video_blended_frames_in_clip':list(range(200,208)),
                              'isolated_clip_blended_frames':list(range(211,219)),
                              'official_infer_len':32,'official_overlap':10,'frame_step':22,
                              'full_video_window_starts_near_clip':[176,198],
                              'isolated_clip_window_starts_original_frames':[187,209]}}
    for label, section in [('context','context_same_resolution'),('resolution','resolution_same_context')]:
        for key in METRICS:
            summary[section][key]=describe([r[f'{label}_delta_{key}'] for r in pair_rows])
        for key in ['image_median_shift_m','image_median_abs_change_m','image_p90_abs_change_m',
                    'image_affine_slope','image_affine_intercept_m','image_pearson','center_after_global_shift_m']:
            summary[section][key]=describe([r[f'{label}_{key}'] for r in pair_rows])
        context_delta=np.array([r[f'{label}_delta_center_m'] for r in pair_rows])
        bg_delta=np.array([r[f'{label}_delta_bg_quadratic5_9_at_center_m'] for r in pair_rows])
        resid_delta=np.array([r[f'{label}_delta_center_minus_quadratic5_9_m'] for r in pair_rows])
        summary[section]['center_background_delta_pearson']=float(np.corrcoef(context_delta,bg_delta)[0,1])
        summary[section]['local_residual_abs_below_0_05m_count']=int((abs(resid_delta)<.05).sum())

    for name in NAMES:
        d={}
        for key in METRICS:
            d[f'abs_adjacent_{key}']=describe([abs(r[f'{name}_delta_{key}']) for r in step_rows])
        for key in ['static_pixel_median_abs_change_m','static_pixel_p90_abs_change_m', 'delta_image_median_m']:
            d[key]=describe([r[f'{name}_{key}'] for r in step_rows])
        summary['adjacent_change'][name]=d
    summary['anomaly_rules']={'context_center':'top 4 by absolute paired center difference',
                              'context_local_residual':'top 4 by absolute paired local residual difference',
                              'static_temporal':'top 4 by median absolute change over RGB-stable sampled pixels'}
    summary['anomalies']={
        'context_center_frames':sorted(pair_rows,key=lambda r:abs(r['context_delta_center_m']),reverse=True)[:4],
        'context_residual_frames':sorted(pair_rows,key=lambda r:abs(r['context_delta_center_minus_quadratic5_9_m']),reverse=True)[:4],
        'static_temporal_by_group':{name:[int(r['to_frame']) for r in sorted(step_rows,key=lambda r:r[f'{name}_static_pixel_median_abs_change_m'],reverse=True)[:4]] for name in NAMES}}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

    fig,axes=plt.subplots(4,1,figsize=(14,11),sharex=True,layout='constrained')
    for ax,key in zip(axes[:3],METRICS):
        for name in NAMES:
            ax.plot(ids,[r[f'{name}_{key}'] for r in frame_rows],'.-',ms=3,lw=1.25,color=COLORS[name],label=LABELS[name])
        annotate_windows(ax);ax.set_ylabel('predicted m');ax.set_title(SHORT[key]);ax.grid(alpha=.2)
    axes[0].legend(ncol=3,fontsize=8)
    for name in NAMES:
        axes[3].plot(ids,[r[f'{name}_image_median_m'] for r in frame_rows],'.-',ms=3,lw=1.2,color=COLORS[name],label=LABELS[name])
    annotate_windows(axes[3]);axes[3].set_title('whole-image median depth (every 8th source pixel)')
    axes[3].set_ylabel('predicted m');axes[3].set_xlabel('original video frame (0-based)');axes[3].grid(alpha=.2)
    fig.suptitle('Same frames; temporal context and resolution comparisons. Shading marks official overlap blends.',fontsize=12)
    fig.savefig(OUT/'presentation_depth_curves.png');plt.close(fig)

    fig,axes=plt.subplots(4,1,figsize=(14,11),sharex=True,layout='constrained')
    context_keys=['center_m','bg_quadratic5_9_at_center_m','center_minus_quadratic5_9_m','image_median_shift_m']
    titles=['Shuttle pixel shift','Nearby fitted background shift','Local shuttle residual shift','Whole-image median pixel shift']
    for ax,key,title in zip(axes,context_keys,titles):
        vals=[r[f'context_delta_{key}'] if key in METRICS else r['context_image_median_shift_m'] for r in pair_rows]
        ax.plot(ids,vals,'o-',ms=3,color='#8c509d');ax.axhline(0,color='black',lw=.6)
        annotate_windows(ax);ax.set_title('392 isolated clip minus 392 full video: '+title)
        ax.set_ylabel('difference (m)');ax.grid(alpha=.2)
    marked=sorted(set([int(r['frame']) for r in summary['anomalies']['context_center_frames']+summary['anomalies']['context_residual_frames']]))
    for f in marked:
        value=pair_rows[f-187]['context_delta_center_minus_quadratic5_9_m']
        axes[2].annotate(str(f),(f,value),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    axes[-1].set_xlabel('original video frame (0-based)')
    fig.suptitle('At matched input size, clip extraction changes scene depth more than local shuttle contrast',fontsize=12)
    fig.savefig(OUT/'presentation_context_differences.png');plt.close(fig)

    fig,axes=plt.subplots(4,1,figsize=(14,10),sharex=True,layout='constrained')
    xs=ids[1:]
    for ax,key in zip(axes[:3],METRICS):
        for name in NAMES:
            ax.plot(xs,[r[f'{name}_delta_{key}'] for r in step_rows],'.-',ms=3,lw=1,color=COLORS[name],label=LABELS[name])
        ax.axhline(0,color='black',lw=.6);annotate_windows(ax);ax.set_title('adjacent-frame change: '+SHORT[key]);ax.set_ylabel('Δ m');ax.grid(alpha=.2)
    axes[0].legend(ncol=3,fontsize=8)
    for name in NAMES:
        axes[3].plot(xs,[r[f'{name}_static_pixel_median_abs_change_m'] for r in step_rows],'.-',ms=3,lw=1,color=COLORS[name],label=LABELS[name])
    annotate_windows(axes[3]);axes[3].set_title('median absolute depth change on source RGB-stable pixels')
    axes[3].set_ylabel('|Δ| m');axes[3].set_xlabel('new frame in adjacent pair');axes[3].grid(alpha=.2)
    fig.suptitle('Temporal smoothness is descriptive; it is not depth accuracy',fontsize=12)
    fig.savefig(OUT/'presentation_adjacent_changes.png');plt.close(fig)

    selected=[195,203,208,213,218]
    fig,axes=plt.subplots(len(selected),4,figsize=(14,15),layout='constrained')
    for rownum,f in enumerate(selected):
        i=f-187
        a=depths['392_existing'][i,::8,::8]
        b=depths['392_clip'][i,::8,::8]
        delta=b-a;global_shift=float(np.median(delta));detrended=delta-global_shift
        lo,hi=np.percentile(np.concatenate([a.ravel(),b.ravel()]),[2,98])
        lim=max(.05,float(np.percentile(abs(delta),98)))
        lim2=max(.05,float(np.percentile(abs(detrended),98)))
        for col,(im,title,cmap,vmin,vmax) in enumerate([
            (a,'392 full-video','viridis',lo,hi),(b,'392 clip','viridis',lo,hi),
            (delta,f'clip - full; median {global_shift:+.3f} m','coolwarm',-lim,lim),
            (detrended,'difference after median shift','coolwarm',-lim2,lim2)]):
            m=axes[rownum,col].imshow(im,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest')
            x,y=xy[i];axes[rownum,col].plot(x/8,y/8,'r+',ms=5)
            axes[rownum,col].set_title(f'f{f}: {title}',fontsize=8);axes[rownum,col].axis('off')
            if col in [1,2,3]:fig.colorbar(m,ax=axes[rownum,col],shrink=.6,label='m')
    fig.suptitle('Context difference maps: same frame and size; maps sampled every 8 px, red cross is shuttle proxy')
    fig.savefig(OUT/'presentation_context_maps.png');plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k in ('context_same_resolution','resolution_same_context','adjacent_change','anomalies')},ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
