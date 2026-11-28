"""Bounds-only experiment against original A; no endpoint loss or time fix."""
import argparse
import difflib
import inspect
import json
import linecache
import sys
import textwrap
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from ai_badminton.rally_reconstructor import RallyReconstructor
import ai_badminton.rally_reconstructor as original_module
from diagnose_baseline_jumps import read_inputs,write_json,observe_loss
from validate_calibration_and_time import capture,metrics
import run_real_rally_endpoint_ablation as shared

ROOT=Path(__file__).resolve().parents[2]
DATA=shared.DATA
CACHE=shared.CACHE
LABELS=['A_original','Bounds_frozen','Bounds_sequential']


def derive(out):
    src=textwrap.dedent(inspect.getsource(RallyReconstructor.reconstruct_one_hit))
    marker='    camProj = self.court3d.camProj\n'
    extra='''    # EXPERIMENT ONLY: minimally include inherited seed in POSITION bounds.
    # Velocity/C bounds, initial guess, loss and export remain original.
    if s3d is not None:
        for axis in range(3):
            lo, hi = bounds[axis]
            bounds[axis] = (min(lo, float(s3d[axis])), max(hi, float(s3d[axis])))

'''
    assert src.count(marker)==1
    derived=src.replace(marker,extra+marker)
    (out/'bounds_only_source_diff.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),derived.splitlines(True),fromfile='original',tofile='bounds_only')),encoding='utf-8')
    name=str(out/'bounds_only_method.txt');Path(name).write_text(derived,encoding='utf-8')
    linecache.cache[name]=(len(derived),None,derived.splitlines(True),name)
    ns=dict(original_module.__dict__);exec(compile(derived,name,'exec'),ns)
    return ns['reconstruct_one_hit']


def check_bounds(old,new,seed):
    expected=old.copy()
    if seed is not None:
        expected[:3,0]=np.minimum(old[:3,0],seed)
        expected[:3,1]=np.maximum(old[:3,1],seed)
    assert np.array_equal(new,expected)


def checks(method,model,refs,out):
    rows=[]
    for r in refs:
        p=np.array(r['parameters']);seed=shared.seed_of(r)
        fa,a=capture(RallyReconstructor.reconstruct_one_hit,model,r,seed,30,p)
        fb,b=capture(method,model,r,seed,30,p)
        sa,ta=observe_loss(a['fun'],p);sb,tb=observe_loss(b['fun'],p)
        assert np.array_equal(fa,fb) and np.array_equal(sa,sb) and ta==tb
        assert np.isclose(a['result'].fun,r['objective'],rtol=1e-10,atol=1e-8)
        assert np.array_equal(a['initial'],b['initial'])
        check_bounds(a['bounds'],b['bounds'],seed)
        assert a['kwargs']['method']==b['kwargs']['method']=='SLSQP'
        rows.append(dict(shot=r['shot_index'],loss_equal=True,samples_equal=True,export_equal=True,
            initial_equal=True,changed_bound_entries=int(np.sum(a['bounds']!=b['bounds']))))
    pd.DataFrame(rows).to_csv(out/'minimum_checks.csv',index=False)
    print('PASS: 15 original objectives/samples/rollouts identical; only seed-position bounds differ.',flush=True)


def solve(label,method,model,refs,sequential,out):
    seed=None;records=[];arrays={}
    for r in refs:
        if not sequential: seed=shared.seed_of(r)
        incoming=None if seed is None else seed.copy()
        # Capture old initialization and bounds for this exact seed WITHOUT solving.
        _,old=capture(RallyReconstructor.reconstruct_one_hit,model,r,seed,30,np.array(r['parameters']))
        start=time.perf_counter();full,info=capture(method,model,r,seed,30)
        res=info['result'];check_bounds(old['bounds'],info['bounds'],seed)
        assert np.array_equal(old['initial'],info['initial'])
        assert len(full)==r['end']-r['start']+1 and np.isfinite(full).all()
        target=np.array([model.trajectory.X[r['end']],model.trajectory.Y[r['end']]])
        gate=float(np.linalg.norm(model.court3d.project_uv(full[-1])-target))
        shift=0. if incoming is None else float(np.linalg.norm(res.x[:3]-incoming))
        records.append(dict(shot_index=r['shot_index'],start=r['start'],end=r['end'],s3d=incoming,
            initial=info['initial'],original_bounds=old['bounds'],bounds=info['bounds'],parameters=res.x,
            success=bool(res.success),status=int(res.status),message=str(res.message),iterations=int(res.nit),
            objective=float(res.fun),gate_error_px=gate,carry_to_next=bool(gate<40),
            origin_shift_m=shift,seconds=time.perf_counter()-start))
        arrays['shot_'+str(r['shot_index'])]=full
        seed=full[-1] if gate<40 else None
        write_json(out/(label+'_optimizer.json'),records)
        np.savez_compressed(out/(label+'.npz'),**arrays)
        print('{} shot {} success={} gate={:.3f}px origin_shift={:.3g}m'.format(label,r['shot_index'],res.success,gate,shift),flush=True)
    return records,arrays


def figures(sh,bd,ep,out):
    fig,axs=plt.subplots(2,2,figsize=(13,8))
    for label,color in zip(LABELS,['#244b5a','#d29a24','#7754ac']):
        s=sh[sh.variant==label];b=bd[bd.variant==label];e=ep[ep.variant==label]
        kw=dict(label=label,color=color,marker='o',markersize=3)
        axs[0,0].plot(s.shot,s.mean_px,**kw);axs[0,1].plot(e.shot,e.export_endpoint_error_px,**kw)
        axs[1,0].plot(b.frame,b.same_time_gap_m,**kw);axs[1,1].plot(s.shot,s.max_xy_overflow_m,**kw)
    for a,title,x,y in [(axs[0,0],'Mean reprojection','Shot','px'),(axs[0,1],'Exported end-hit residual (includes filled target)','Shot','px'),(axs[1,0],'Same-time boundary gap','Hit frame','m'),(axs[1,1],'Maximum XY overflow','Shot','m')]:
        a.set_title(title);a.set_xlabel(x);a.set_ylabel(y);a.grid(alpha=.25)
    axs[0,1].axhline(40,ls='--',color='gray')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3)
    fig.suptitle('Bounds only: include inherited seed; original loss/timing/calibration retained')
    fig.tight_layout(rect=(0,.05,1,.95));fig.savefig(out/'01_bounds_multimetric.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4),sharey=True)
    for ax,label in zip(axs,LABELS):
        e=ep[ep.variant==label]
        ax.plot(e.shot,e.loss_endpoint_error_px,'o-',label='Loss-origin terminal')
        ax.plot(e.shot,e.export_endpoint_error_px,'s--',label='Export terminal')
        ax.set_title(label);ax.set_xlabel('Shot');ax.grid(alpha=.25)
    axs[0].set_ylabel('Same-time terminal residual (px)');axs[-1].legend()
    fig.tight_layout();fig.savefig(out/'02_bounds_loss_vs_export.png',dpi=180);plt.close(fig)


def report(sums,sh,bd,ep,out):
    compare=bd.pivot(index='frame',columns='variant',values='same_time_gap_m').reset_index()
    compare.to_csv(out/'boundary_comparison.csv',index=False)
    byshot=sh.pivot(index='shot',columns='variant',values='mean_px').reset_index()
    byshot.to_csv(out/'shot_mean_comparison.csv',index=False)
    groups=[]
    for label,e in ep.groupby('variant',sort=False):
        groups.append(dict(variant=label,origin_shift_max_m=e.origin_shift_m.max(),
            loss_end_mean_px=e.loss_endpoint_error_px.mean(),export_end_mean_px=e.export_endpoint_error_px.mean(),
            gate_pass_internal=int(e.iloc[:-1].gate_pass.sum()),gate_pass_all=int(e.gate_pass.sum())))
    group=pd.DataFrame(groups);group.to_csv(out/'origin_and_gate_summary.csv',index=False)
    text='''# Bounds-only 独立实验记录

## 假设与控制变量

仅在 s3d 存在时，把起点 XYZ 的 bounds 最小扩展到包含该 seed，检验导出起点被裁剪造成的平移。新下限 min(old_lower,seed)，新上限 max(old_upper,seed)。seed 本身可场外或地下，故这只是机制检验，不预先保证物理正确。

以原始 A baseline 为参照，固定原相机/标注/插值/物理模型/时间采样/接球 prior/40 px gate/SLSQP 默认选项/速度与阻力 bounds。不含 A+End，不含 start prior，不修改 loss 或导出函数。唯一补丁见 bounds_only_source_diff.patch。

Bounds_frozen 使用 A 每段原先的 seed，是分段因果探针；Bounds_sequential 从真实 frame 29、seed=None 开始顺序传递新结果。两组各 15 次优化，共 30 次。A 读取通过输入/source 哈希及逐帧核验的缓存，没有重跑。忽略虚拟 0->29，与原 A 第一条真实 shot 的入段条件一致。

## 最小验证

15 组参数上的旧/新 objective、采样状态和导出轨迹逐项相同，初猜一致；改变的 bounds 严格为包含 seed 的最小扩展，速度/C 不变。每段运行时再核对一次实际入段条件；保存原/新 bounds、seed、p[:3]，直接量化起点分叉，而不假定它自动消失。

## 全局指标

424 个导出帧，frame 29..452；393 个有效原始球观测参加像素评价。接缝使用被省略的前段终点，不把相邻帧正常运动等同于跳变。负高度/越界均不裁剪；原标定的物理尺度疑点仍存在。所有指标不是相对 3D 真值的误差。

'''+shared.md(sums[['variant','mean_px','median_px','p90_px','max_px','gap_median_m','gap_p90_m','gap_max_m','gap_over_1m']])+ '\n\n'+shared.md(sums[['variant','optimizer_successes','optimizer_failures','xy_out_frames','max_xy_overflow_m','negative_z_frames','max_z','crossing_shots']])+ '\n\n## 起点分叉与 gate\n\n'+shared.md(group)+ '\n\n## 全部内部边界\n\n'+shared.md(compare)+'\n\n## 每段平均重投影\n\n'+shared.md(byshot)+'''

![多指标对照](01_bounds_multimetric.png)

![loss与导出的同一终端时刻比较](02_bounds_loss_vs_export.png)

第二张图比较真正终端时刻的 loss-origin 积分与导出位置；不是拿原 loss 最后一个错位像素采样和导出终点混比。filled 结束 hit 仍可能参与 gate，原始有效观测筛选另见逐帧 CSV。

## 文件与隔离

`*_frames.csv` 为 XYZ 和有效观测的投影残差；`*.npz` 为每段包含被省略终点的 N+1 个 XYZ；`*_optimizer.json` 保存完整初值/bounds/参数/状态/seed/gate；endpoint_diagnostics.csv 保存 loss/导出同刻终点和分叉。baseline、输入和历史实验只读，前后 SHA256 见 provenance.json。

环境、日志见 provenance.json 与 run.log。结果解释另见 结论与逐段分析.md。视频将从本次 Bounds_sequential_frames.csv 直接渲染，不重新优化。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve();out.relative_to((ROOT/'diagnostics').resolve())
    assert not out.exists(),'Use a new directory to preserve previous runs'
    out.mkdir(parents=True)
    before=shared.protect(DATA)
    for path in (ROOT/'diagnostics').rglob('*'):
        if path.is_file() and out not in path.parents: before[str(path)]=shared.sha(path)
    start=time.perf_counter()
    with (out/'run.log').open('w',encoding='utf-8') as log:
        oldout,olderr=sys.stdout,sys.stderr;sys.stdout=shared.Tee(oldout,log);sys.stderr=shared.Tee(olderr,log)
        try:
            provenance=json.loads((CACHE/'provenance_replay.json').read_text(encoding='utf-8'))
            assert all(before[k]==v for k,v in provenance['input_and_source_hashes'].items())
            data=read_inputs(DATA);refs=json.loads((CACHE/'original_replay_trace.json').read_text(encoding='utf-8'))[1:]
            shared.REFERENCE=refs
            assert data['fps']==30 and len(refs)==15
            cached=np.load(CACHE/'original_replay_trace.npz')
            arrays={LABELS[0]:{'shot_'+str(i):cached['trajectory_'+str(i+1)] for i in range(15)}}
            a=pd.read_csv(DATA/'reconstructed_3d_baseline_aligned.csv').set_index('frame')
            for r in refs: assert np.allclose(arrays[LABELS[0]]['shot_'+str(r['shot_index'])][:-1],a.loc[r['start']:r['end']-1,['X','Y','Z']],rtol=0,atol=1e-12)
            model=RallyReconstructor(data['court3d'],data['poses'],data['trajectory'],data['hits'])
            method=derive(out);checks(method,model,refs,out)
            records={LABELS[0]:refs}
            for label,seq in [(LABELS[1],False),(LABELS[2],True)]: records[label],arrays[label]=solve(label,method,model,refs,seq,out)
            sums=[];shots=[];boundaries=[];ends=[]
            for label in LABELS:
                s,h,b=metrics(label,arrays[label],refs,data,out)
                s['optimizer_successes']=sum(r['success'] for r in records[label]);s['optimizer_failures']=15-s['optimizer_successes']
                sums.append(s);shots.append(h);boundaries.append(b)
                ends.append(shared.endpoint_audit(label,records[label],arrays[label],model,data['raw_trajectory'],30))
            sums=pd.DataFrame(sums);sh=pd.concat(shots);bd=pd.concat(boundaries);ep=pd.concat(ends)
            assert all(sums.frames==424) and all(sums.observations==393)
            for df,name in [(sums,'summary_all_metrics'),(sh,'per_shot_all_metrics'),(bd,'boundary_all_metrics'),(ep,'endpoint_diagnostics')]: df.to_csv(out/(name+'.csv'),index=False)
            figures(sh,bd,ep,out);report(sums,sh,bd,ep,out)
            print(sums.to_string(index=False),flush=True)
        finally:
            changed=[p for p,h in before.items() if shared.sha(p)!=h]
            write_json(out/'provenance.json',dict(executable=sys.executable,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,seconds=time.perf_counter()-start,
                protected_hashes=before,protected_files_unchanged=not changed,changed_files=changed,requested_optimizations=30))
            sys.stdout=oldout;sys.stderr=olderr
            assert not changed,changed


if __name__=='__main__':main()
