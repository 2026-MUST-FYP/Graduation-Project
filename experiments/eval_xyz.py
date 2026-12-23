"""Compare synchronized rally coordinates. No alignment is estimated from evaluation errors."""
import argparse,json
import numpy as np
import pandas as pd
from pathlib import Path
XYZ=['x_m','y_m','z_m']
def evaluate(estimate,reference,tolerance_ms):
    if not 0<=tolerance_ms<1000:
        raise ValueError('Give a nonnegative time tolerance in ms below 1000.')
    for table in (estimate,reference):
        if not {'time_s',*XYZ}<=set(table.columns):raise ValueError('Need time_s,x_m,y_m,z_m')
        if not np.isfinite(table.time_s).all() or not (table.time_s.diff().dropna()>0).all():
            raise ValueError('Time must be finite, unique and increasing within one rally.')
    pred=estimate.dropna(subset=XYZ).copy()
    ref=reference.dropna(subset=XYZ).copy()
    if len(ref)<2 or len(pred)<1:raise ValueError('No valid positions')
    for table in (pred,ref):
        if not np.isfinite(table[XYZ]).all().all():raise ValueError('Infinite coordinates')
    rt=ref.time_s.to_numpy(float);pt=pred.time_s.to_numpy(float)
    right=rt.searchsorted(pt).clip(0,len(rt)-1)
    left=(right-1).clip(0)
    ix=np.where(abs(rt[left]-pt)<=abs(rt[right]-pt),left,right)
    keep=abs(rt[ix]-pt)<=tolerance_ms/1000+1e-10
    ix=ix[keep]
    if not len(ix):raise ValueError('No synchronized pairs')
    if len(set(ix))!=len(ix):raise ValueError('Reference reused. Check clock, sampling rate or tolerance.')
    pred=pred.loc[keep].copy().reset_index(drop=True);ref=ref.iloc[ix].reset_index(drop=True)
    delta=pred[XYZ].to_numpy()-ref[XYZ].to_numpy()
    dist=np.linalg.norm(delta,axis=1)
    pairs=pd.DataFrame(dict(time_s=pred.time_s,ref_s=ref.time_s,offset_ms=(pred.time_s-ref.time_s)*1000,
        dx_m=delta[:,0],dy_m=delta[:,1],dz_m=delta[:,2],distance_m=dist))
    metrics=dict(predicted=int(keep.size),matched=int(keep.sum()),matched_fraction=float(keep.mean()),
        mean_m=float(dist.mean()),median_m=float(np.median(dist)),p90_m=float(np.percentile(dist,90)),
        axis_mae_m=np.abs(delta).mean(axis=0).tolist(),max_time_offset_ms=float(abs(pairs.offset_ms).max()))
    if 'speed_kmh' in ref and 'speed_kmh' in pred:
        # Caller must supply reference speeds defined over the same forward intervals.
        err=(pred.speed_kmh-ref.speed_kmh).abs()
        pairs['abs_speed_error_kmh']=err
        sample=err[np.isfinite(err)]
        if len(sample):metrics.update(speed_pairs=len(sample),speed_mae_kmh=float(sample.mean()),
            speed_p90_kmh=float(np.percentile(sample,90)),within_25_kmh=float((sample<=25).mean()))
    return metrics,pairs
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('estimate',type=Path);parser.add_argument('reference',type=Path)
    parser.add_argument('out',type=Path);parser.add_argument('--tolerance-ms',type=float,required=True)
    parser.add_argument('--same-speed-intervals',action='store_true')
    args=parser.parse_args()
    ref=pd.read_csv(args.reference)
    if not args.same_speed_intervals:ref=ref.drop(columns=['speed_kmh'],errors='ignore')
    metrics,pairs=evaluate(pd.read_csv(args.estimate),ref,args.tolerance_ms)
    args.out.mkdir(exist_ok=True,parents=True)
    pairs.to_csv(args.out/'paired.csv',index=False)
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)
