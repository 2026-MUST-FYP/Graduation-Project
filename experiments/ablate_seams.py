"""Run with two paths: previous 10-rally experiment root, xsw_monotrack/source."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
def main(base,src):
    sys.path.insert(0,str(src.resolve()))
    sys.path.insert(0,str(base.resolve()))
    from reconstruct import players, geometry
    from stable_reconstruction import fit_rally
    rows=[]; groups={w:dict(errors=[],gaps=[],speed=[]) for w in (0,20)}
    for r in json.loads((base/'inputs.json').read_text(encoding='utf-8-sig')):
        name=r['id'];p=base/'WASB对照'/name
        info=json.loads((p/'fit.json').read_text())
        P=np.asarray(info['projection'])
        h=pd.read_csv(p/'hits.csv');hits=h.hit_frame.to_numpy()
        _,H=geometry(r['match'])
        _,ankles=players([json.loads(line) for line in (p/'refined.jsonl').read_text().splitlines()],H)
        feet=ankles[h.ankle_frame.to_numpy(),(h.hitter=='near').astype(int).to_numpy()]
        np.testing.assert_allclose(feet,h[['foot_x_m','foot_y_m']].to_numpy(),atol=1e-10)
        obs=pd.read_csv(p/'shuttle2d.csv')[['u','v']].to_numpy()
        lab=pd.read_csv(r['label']);ref=lab[['X','Y']].to_numpy(float);ref[lab.Visibility!=1]=np.nan
        assert np.array_equal(lab.Frame,np.arange(len(obs))) and r['fps']==30.
        fs=slice(hits[0],hits[-1]+1)
        for w in groups:
            seg,opt=fit_rally(obs,hits,feet,P,r['fps'],seam_weight=w,net_prior=False)
            assert opt.success,(name,w,opt.message)
            xyz=np.vstack([s[:-1] for s in seg]+[seg[-1][-1:]])
            proj=xyz@P[:,:3].T+P[:,3]
            err=np.linalg.norm(proj[:,:2]/proj[:,2:]-ref[fs],axis=1)
            err=err[np.isfinite(err)]
            gaps=np.array([np.linalg.norm(c[-1]-d[0]) for c,d in zip(seg,seg[1:])])
            speeds=np.concatenate([np.linalg.norm(np.diff(s,axis=0),axis=1)*r['fps']*3.6 for s in seg])
            if w==20:assert abs(err.mean()-info['mean_px'])<.001,(name,err.mean(),info['mean_px'])
            groups[w]['errors'].extend(err);groups[w]['gaps'].extend(gaps);groups[w]['speed'].extend(speeds)
            rows.append([name,w,len(gaps),gaps.mean(),np.median(gaps),gaps.max(),len(err),err.mean(),np.percentile(err,90)])
        print(name,flush=True)
    dest=Path(__file__).resolve().parent
    pd.DataFrame(rows,columns='rally seam_weight n_seams mean_gap_m median_gap_m max_gap_m n_visible mean_px p90_px'.split()).to_csv(dest/'seam_by_rally.csv',float_format='%.6f',index=False)
    result={}
    for w,s in groups.items():
        g=np.array(s['gaps']);e=np.array(s['errors'])
        assert len(g)==108 and len(e)==2858
        result[str(w)]={'seams':len(g),'mean_gap_m':g.mean(),'p90_gap_m':np.percentile(g,90),'median_gap_m':np.median(g),'max_gap_m':g.max(),'visible':len(e),'mean_px':e.mean(),'p90_px':np.percentile(e,90)}
    result['mean_abs_change_kmh']=np.mean(np.abs(np.asarray(groups[0]['speed'])-groups[20]['speed']))
    (dest/'seam_summary.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
