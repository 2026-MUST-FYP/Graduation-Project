"""Design calculations, not hardware measurements. All errors are axial depth errors."""
from pathlib import Path
import os,json,argparse
ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'.matplotlib')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sigma_depth(z,f,b,sigma_d):return z*z*sigma_d/(f*b)
def exact_bound(z,f,b,epsilon_d):
    """Worst absolute error when ONLY disparity has a strict bounded error."""
    return z*z*epsilon_d/(f*b-z*epsilon_d) if f*b>z*epsilon_d else float('inf')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=float,default=.8)
    ap.add_argument('--focal-px',type=float,default=2000)
    ap.add_argument('--sigma-disparity',type=float,default=.2)
    ap.add_argument('--target-error-m',type=float,default=.05)
    ap.add_argument('--confidence-multiplier',type=float,default=1.96)
    args=ap.parse_args()
    assert min(vars(args).values())>0
    out=ROOT/'stereo_results';out.mkdir(exist_ok=True)
    rows=[]
    for b in [.12,.4,.8,1.2,1.6]:
        for f in [1000,2000,4000]:
            for sd in [.1,.2,.5,1.]:
                for z in [5,10,15,15.4,16.4,20]:
                    sig=sigma_depth(z,f,b,sd)
                    rows.append({'baseline_m':b,'focal_px':f,'sigma_disparity_px':sd,'depth_m':z,'nominal_disparity_px':f*b/z,'sigma_depth_m':sig,'approx_95_abs_error_m':1.96*sig,'hfov_deg_at_1920_width':np.degrees(2*np.arctan(1920/(2*f))),'common_width_at_this_depth_m_parallel':1920*z/f-b})
    pd.DataFrame(rows).to_csv(out/'parameter_sweep.csv',index=False)
    limits=[]
    for f in [1000,2000,4000]:
        for sd in [.1,.2,.5,1]:
            for target in [.01,.02,.05,.1]:
                limits.append({'baseline_m':.8,'focal_px':f,'sigma_disparity_px':sd,'target_abs_depth_error_m':target,'approx_95_depth_limit_m':np.sqrt(target*f*.8/(1.96*sd))})
    pd.DataFrame(limits).to_csv(out/'conditional_depth_limits.csv',index=False)
    # Monte Carlo checks formula against exact reciprocal triangulation.
    rng=np.random.default_rng(20261113);checks=[]
    for z in [5,10,15,20]:
        f,b,sd=2000,.8,.2;d=f*b/z
        noise=rng.normal(0,sd,200000);recovered=f*b/(d+noise);error=recovered-z
        theoretical=sigma_depth(z,f,b,sd)
        observed=error.std();relative=abs(observed/theoretical-1)
        assert relative<.02
        eps=.5;ends=f*b/np.array([d-eps,d+eps]);maximum=np.max(abs(ends-z))
        assert np.isclose(maximum,exact_bound(z,f,b,eps))
        checks.append({'depth_m':z,'theoretical_sigma_m':theoretical,'monte_carlo_sigma_m':observed,'monte_carlo_p95_abs_error_m':np.quantile(abs(error),.95),'bound_if_disparity_strictly_within_half_pixel_m':maximum,'trials':len(noise)})
    pd.DataFrame(checks).to_csv(out/'formula_verification.csv',index=False)
    requested={'inputs':vars(args),'approx_depth_limit_m':np.sqrt(args.target_error_m*args.focal_px*args.baseline/(args.confidence_multiplier*args.sigma_disparity)), 'sigma_depth_at15m':sigma_depth(15,args.focal_px,args.baseline,args.sigma_disparity),'approx95_at15m':1.96*sigma_depth(15,args.focal_px,args.baseline,args.sigma_disparity),'assumptions':'Rectified parallel pinhole stereo; zero-mean Gaussian disparity noise; perfect synchronization, known exact calibration, correct correspondence. No hardware performance guarantee.'}
    (out/'requested_scenario.json').write_text(json.dumps(requested,indent=2),encoding='utf-8')
    z=np.linspace(2,22,200)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for f,sd in [(1000,.5),(2000,.2),(4000,.1)]:ax.plot(z,1.96*sigma_depth(z,f,.8,sd)*100,label=f'f={f}px, disparity sigma={sd}px')
    ax.axhline(5,color='black',ls='--',lw=1,label='5 cm illustrative target')
    ax.axvline(15.4,color='gray',ls=':',label='Far baseline: 13.4+2 m (axial example)')
    ax.set(xlabel='Axial depth (m)',ylabel='Approx. 95% absolute depth error (cm)',ylim=(0,45),title='Conditional stereo uncertainty, baseline 0.8 m')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'depth_uncertainty.png',dpi=170);plt.close(fig)
    # Motion-induced disparity example: horizontal velocity, horizontal parallel stereo.
    motion=[]
    for speed in [10,30,50]:
        for dt in [.0001,.0005,.001]:
            for z0 in [10,15,20]:
                sd_sync=2000*speed*dt/z0
                motion.append({'horizontal_speed_m_s':speed,'exposure_midpoint_offset_s':dt,'depth_m':z0,'induced_disparity_px':sd_sync,'first_order_depth_bias_m':z0*speed*dt/.8})
    pd.DataFrame(motion).to_csv(out/'synchronization_examples.csv',index=False)
    print(json.dumps(requested,indent=2))

if __name__=='__main__':main()
