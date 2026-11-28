"""Isolated A+End experiment. Original pixel timing and all solver settings retained.

Only append the end-hit observation to the original L6 pixel sum, using the
loss trajectory after 30*N position updates. Does NOT fix the seed/export bug.
Artifacts are restricted to a new directory under repository diagnostics/.
"""
import argparse
import difflib
import hashlib
import inspect
import json
import linecache
import sys
import textwrap
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from ai_badminton.rally_reconstructor import RallyReconstructor
import ai_badminton.rally_reconstructor as original_module
from diagnose_baseline_jumps import read_inputs, write_json, observe_loss
from validate_calibration_and_time import capture, metrics

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / 'data/TrackNetV2/real_rally_work/real_rally_001'
CACHE = ROOT / 'diagnostics/real_rally_001_baseline_jumps'
BASE = 'A_original'
FROZEN = 'AplusEnd_frozen'
SEQ = 'AplusEnd_sequential'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def protect(folder):
    paths = list(folder.rglob('*')) + list(CACHE.rglob('*'))
    paths += list((ROOT/'python/ai-badminton/src').rglob('*.py'))
    paths += list((ROOT/'python/ai-badminton').glob('*.py'))
    return {str(p): sha(p) for p in paths if p.is_file() and '__pycache__' not in p.parts}


def make_method(out):
    source = textwrap.dedent(inspect.getsource(RallyReconstructor.reconstruct_one_hit))
    marker = '        pinv = 1. / pord\n'
    assert source.count(marker) == 1
    extra = '''        # EXPERIMENT A+End: same L6 weight; original loop/timing untouched.
        # x is the loss-origin state after exactly substeps*N position updates.
        endpoint_loss = 0.0
        end_tid = T[1]
        if self.trajectory.X[end_tid] != 0 and self.trajectory.X[end_tid] == self.trajectory.X[end_tid]:
            end_q = camProj[:, :3] @ x + camProj[:, 3]
            end_uv = end_q[:2] / end_q[2]
            end_obs = np.array([self.trajectory.X[end_tid], self.trajectory.Y[end_tid]])
            endpoint_loss = np.linalg.norm(end_uv - end_obs, ord=pord)**pord
            loss += endpoint_loss

'''
    derived = source.replace(marker, extra + marker)
    (out/'AplusEnd_source_diff.patch').write_text(''.join(difflib.unified_diff(
        source.splitlines(True), derived.splitlines(True), fromfile='original', tofile='AplusEnd')), encoding='utf-8')
    # Save the exact compiled function, so the experiment remains inspectable.
    filename = str(out/'AplusEnd_method.txt')
    Path(filename).write_text(derived, encoding='utf-8')
    linecache.cache[filename] = (len(derived), None, derived.splitlines(True), filename)
    namespace = dict(original_module.__dict__)
    exec(compile(derived, filename, 'exec'), namespace)
    return namespace['reconstruct_one_hit']


def seed_of(r):
    return None if r['s3d'] is None else np.array(r['s3d'], dtype=float)


def raw_valid(row):
    return bool(row.Visibility == 1 and row.X != 0 and row.Y != 0 and np.isfinite([row.X, row.Y]).all())


def minimum_checks(model, records, method, fps, out):
    rows = []
    for r in records:
        p = np.array(r['parameters']); seed = seed_of(r)
        full_a, a = capture(RallyReconstructor.reconstruct_one_hit, model, r, seed, fps, p)
        full_e, e = capture(method, model, r, seed, fps, p)
        samples_a, terms_a = observe_loss(a['fun'], p)
        samples_e, terms_e = observe_loss(e['fun'], p)
        # Independently evaluate the same original rollout with the loss origin.
        p_loss = p.copy()
        if seed is not None:
            p_loss[:3] = seed
        loss_full, _ = capture(RallyReconstructor.reconstruct_one_hit, model, r, seed, fps, p_loss)
        obs = np.array([model.trajectory.X[r['end']], model.trajectory.Y[r['end']]])
        residual = model.court3d.project_uv(loss_full[-1]) - obs
        end_term = np.linalg.norm(residual, ord=6)**6
        expected = (terms_a['loss'] + end_term)**(1/6) + (terms_a['norm_scale'] * terms_a['drift_loss'])**(1/6)
        assert np.allclose(a['result'].fun, r['objective'], rtol=1e-10, atol=1e-8)
        assert np.array_equal(samples_a, samples_e), 'Original pixel sample states changed'
        assert np.array_equal(full_a, full_e), 'Export rollout changed at fixed parameters'
        assert terms_a['drift_loss'] == terms_e['drift_loss']
        assert terms_a['out_loss'] == terms_e['out_loss']
        assert np.array_equal(a['initial'], e['initial']) and np.array_equal(a['bounds'], e['bounds'])
        assert a['kwargs']['method'] == e['kwargs']['method'] == 'SLSQP'
        assert np.isclose(e['result'].fun, expected, rtol=1e-10, atol=1e-8)
        rows.append(dict(shot=r['shot_index'],old_samples=len(samples_a),new_samples=len(samples_e)+1,
            original_objective=a['result'].fun,endpoint_L6_power=end_term,
            new_objective=e['result'].fun,formula_delta=e['result'].fun-expected,
            sample_states_identical=True,receiver_term_identical=True,export_identical=True))
    pd.DataFrame(rows).to_csv(out/'minimum_checks.csv', index=False)
    print('PASS: 15 fixed-parameter checks; only the end-hit term is added.', flush=True)


def solve(label, method, model, records, fps, sequential, out):
    incoming = None; arrays = {}; results = []
    for r in records:
        if not sequential:
            incoming = seed_of(r)
        seed = None if incoming is None else incoming.copy()
        start = time.perf_counter()
        full, info = capture(method, model, r, seed, fps)
        if not sequential:
            assert np.array_equal(info['initial'], np.array(r['initial']))
            assert np.array_equal(info['bounds'], np.array(r['bounds']))
        res = info['result']
        assert len(full) == r['end']-r['start']+1
        if not np.isfinite(full).all():
            write_json(out/'nonfinite_failure.json', dict(variant=label,shot=r['shot_index'],parameters=res.x))
            raise RuntimeError('Nonfinite trajectory; recorded, no fabricated continuation')
        obs = np.array([model.trajectory.X[r['end']], model.trajectory.Y[r['end']]])
        gate = float(np.linalg.norm(model.court3d.project_uv(full[-1])-obs))
        results.append(dict(shot_index=r['shot_index'],start=r['start'],end=r['end'],s3d=seed,
            initial=info['initial'],bounds=info['bounds'],parameters=res.x,success=bool(res.success),
            status=int(res.status),message=str(res.message),iterations=int(res.nit),objective=float(res.fun),
            gate_error_px=gate,carry_to_next=bool(gate<40),seconds=time.perf_counter()-start))
        arrays['shot_'+str(r['shot_index'])] = full
        # Exactly the original real-shot carry rule, even for a finite failed solve.
        incoming = full[-1] if gate < 40 else None
        np.savez_compressed(out/(label+'.npz'), **arrays)
        write_json(out/(label+'_optimizer.json'), results)
        print('{} shot {} [{}->{}] success={} gate={:.3f}px ({:.1f}s)'.format(
            label,r['shot_index'],r['start'],r['end'],res.success,gate,results[-1]['seconds']), flush=True)
    return results, arrays


def endpoint_audit(label, recs, arrays, model, raw, fps):
    rows = []
    for r in recs:
        p = np.array(r['parameters']); seed = seed_of(r)
        p_loss = p.copy()
        if seed is not None:
            p_loss[:3] = seed
        # Original rollout, no optimization, yields exact loss-origin terminal x.
        lookup = dict(r, s2d=REFERENCE[r['shot_index']]['s2d'], e2d=REFERENCE[r['shot_index']]['e2d'])
        loss_full, _ = capture(RallyReconstructor.reconstruct_one_hit, model, lookup, seed, fps, p_loss)
        export = arrays['shot_'+str(r['shot_index'])]
        used = np.array([model.trajectory.X[r['end']], model.trajectory.Y[r['end']]])
        actual = raw.iloc[r['end']]; valid = raw_valid(actual)
        loss_uv = model.court3d.project_uv(loss_full[-1]); export_uv = model.court3d.project_uv(export[-1])
        row = dict(variant=label,shot=r['shot_index'],end=r['end'],raw_observed=valid,
            target_kind='raw' if valid else 'filled',used_u=used[0],used_v=used[1],
            raw_u=actual.X,raw_v=actual.Y,loss_endpoint_error_px=float(np.linalg.norm(loss_uv-used)),
            export_endpoint_error_px=float(np.linalg.norm(export_uv-used)),
            valid_raw_endpoint_error_px=float(np.linalg.norm(export_uv-[actual.X,actual.Y])) if valid else np.nan,
            gate_pass=bool(np.linalg.norm(export_uv-used)<40),inherited=seed is not None,
            origin_shift_m=float(np.linalg.norm(p[:3]-seed)) if seed is not None else 0.)
        for prefix, xyz in [('loss_endpoint',loss_full[-1]),('export_endpoint',export[-1]),('export_start',export[0])]:
            for axis, value in zip('XYZ',xyz):
                row[prefix+'_'+axis] = value
        rows.append(row)
    return pd.DataFrame(rows)


def plots(shots, boundaries, endpoints, out):
    colors = {BASE:'#244b5a',FROZEN:'#d29a24',SEQ:'#7754ac'}
    fig, ax = plt.subplots(2,2,figsize=(13,8))
    for label in colors:
        s=shots[shots.variant==label]; b=boundaries[boundaries.variant==label]; e=endpoints[endpoints.variant==label]
        kw=dict(label=label,color=colors[label],marker='o',markersize=3)
        ax[0,0].plot(s.shot,s.mean_px,**kw)
        ax[0,1].plot(e.shot,e.export_endpoint_error_px,**kw)
        ax[1,0].plot(b.frame,b.same_time_gap_m,**kw)
        ax[1,1].plot(s.shot,s.max_xy_overflow_m,**kw)
    for a,title,x,y in [(ax[0,0],'Per-shot mean reprojection','Shot','px'),
        (ax[0,1],'Exported endpoint vs used end-hit target','Shot','px'),
        (ax[1,0],'Same-time boundary gaps (including omitted endpoint)','Hit frame','m'),
        (ax[1,1],'Maximum ground-boundary overflow','Shot','m')]:
        a.set_title(title);a.set_xlabel(x);a.set_ylabel(y);a.grid(alpha=.25)
    ax[0,1].axhline(40,color='gray',linestyle='--',label='40 px gate')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',ncol=3)
    fig.suptitle('A+End: original timing retained; baseline calibration retained')
    fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(out/'01_endpoint_multimetric.png',dpi=180);plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
    for a,label in zip(axes,colors):
        e=endpoints[endpoints.variant==label]
        a.plot(e.shot,e.loss_endpoint_error_px,'o-',label='Loss-origin endpoint')
        a.plot(e.shot,e.export_endpoint_error_px,'s-',label='Exported endpoint')
        filled=e[~e.raw_observed]
        a.scatter(filled.shot,filled.export_endpoint_error_px,marker='x',s=100,color='red',label='Filled target')
        a.axhline(40,color='gray',linestyle='--');a.set_title(label);a.set_xlabel('Shot');a.grid(alpha=.25)
    axes[0].set_ylabel('Endpoint residual vs used target (px)');axes[-1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'02_loss_vs_export_endpoints.png',dpi=180);plt.close(fig)


def md(df):
    def fmt(x):
        return '{:.3f}'.format(x) if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns)]+
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])


def report(summary, shots, boundaries, endpoints, out):
    overall=md(summary[['variant','mean_px','median_px','p90_px','max_px','gap_median_m','gap_p90_m','gap_max_m','gap_over_1m']])
    physical=md(summary[['variant','optimizer_successes','optimizer_failures','xy_out_frames','max_xy_overflow_m','negative_z_frames','crossing_shots','max_z']])
    gate=[]
    for label,e in endpoints.groupby('variant',sort=False):
        for kind, sub in e.groupby('target_kind'):
            gate.append(dict(variant=label,target=kind,count=len(sub),loss_end_mean_px=sub.loss_endpoint_error_px.mean(),
                export_end_mean_px=sub.export_endpoint_error_px.mean(),gate_passes=int(sub.gate_pass.sum())))
    gate_table=pd.DataFrame(gate);gate_table.to_csv(out/'endpoint_group_summary.csv',index=False)
    pairs=boundaries.pivot(index='frame',columns='variant',values='same_time_gap_m').reset_index()
    pairs['seq_delta_m']=pairs[SEQ]-pairs[BASE]
    pairs.to_csv(out/'boundary_comparison.csv',index=False)
    comp=shots.pivot(index='shot',columns='variant',values='mean_px').reset_index()
    comp['seq_delta_px']=comp[SEQ]-comp[BASE]
    comp.to_csv(out/'shot_mean_comparison.csv',index=False)
    text='''# A+End 独立实验记录

## 目的与唯一算法变化

检验“原公开代码不拟合结束 hit 的二维球观测，是否参与导致终点投影偏差和击球接缝”。本实验保留原始时间采样，向原 L6 像素残差和追加结束 hit 的 `||project(x_end)-observation[end]||_6^6`，再开六次根，权重与其他观测相同。x_end 为 loss 起点积分 30N 次位置更新后的状态；不增加飞行时长，不移动原接球 prior 时刻。

## 隔离与控制变量

- 原始 A 读取已经精确重放的缓存，并逐帧核对正式 baseline CSV；未重新优化 A。
- AplusEnd_frozen：15 段分别使用 A 的入段 s3d、初猜、bounds，隔离直接作用。它是分段因果对照，不能视作完整顺序算法。
- AplusEnd_sequential：从第一个真实 hit、s3d=None 起顺序处理 15 段，用自身导出终点和原 `<40 px` gate 传递 seed。
- 只优化这两组共 30 次，不运行 B/time-alignment 或 start-prior 变体。SLSQP、默认 options、物理积分、loss/export 起点分叉、未生效的 out_loss、标定、脚点、hit、fps 全部保留。
- 结束 hit 的目标沿用同一个 Trajectory(interp=True)。缺失球点的填补值明确标记，不当真实观测；分开统计 raw/filled 终点。保留原始 X 非零/非 NaN 接纳规则。
- 每段内部仍不正确对齐原观测时刻（30k+29 更新）；新增终点项单独用真正的终端状态。这是 A+End 的设计，不能声称全段时间已对齐。
- 真正的 15 段导出仍为 29..452 共 424 行，含端点的 N+1 位置另存 npz。无虚拟 0->29 优化，不裁剪异常输出。

## 最小验证与环境

`minimum_checks.csv` 在 A 的 15 组参数上验证：原 objective 与缓存一致；原有观测位置逐项不变；receiver/out 项不变；导出结果不变；新 objective 恰好等于旧像素和加终点六次幂再开根的公式。这是固定参数检查，没有调用优化。环境与执行时长、文件 SHA256 见 `provenance.json`；新目录独立保存全部产物。

## 结果

424 个输出帧；像素统计仅使用其中原始有效的 393 帧。单位 px 的残差不是真实 3D 误差。same_time gap 比较前段被省略的 hit 终点与后段 hit 起点。frozen 的 gap 仅供诊断，不代表顺序传播。

'''+overall+'\n\n### 物理诊断与优化状态\n\n'+physical+'''

跨网仅判断离散 Y 是否跨过 6.7，不保证超过网高；越界按原标定 `[0,6.1]×[0,13.4]`、容差 1e-6。原标定仍有单打/双打物理身份疑点，不能把这里的米数当真实 3D 精度。

### 结束 hit：loss 使用的轨迹与导出轨迹分开看

'''+md(gate_table)+'''

gate_passes 包含最后 hit 的投影检查；最后 hit 没有下一段。raw/filled 是目标来源，不是优化状态。新增项控制的是 loss 轨迹的终点；若 s3d 与 p[:3] 不同，导出终点仍会平移，不能把 loss 项变小等同于 CSV 结果变好。

### 全部 14 个内部边界

'''+md(pairs)+ '\n\n### 全部 15 个 shot 平均重投影\n\n'+md(comp)+'''

## 图像与输出

![原始与 A+End 多指标](01_endpoint_multimetric.png)

左上为每段平均像素误差；右上为导出终点对当前目标的残差（含填补），虚线为 40 px 门限；左下为同刻接缝；右下为最大场外超量。不要只看某一项下降。

![loss 与导出终点](02_loss_vs_export_endpoints.png)

每个子图一组实验：比较 loss-origin 与导出终点残差。红叉标记插值目标；两曲线分离时检查 origin_shift_m。

- `AplusEnd_source_diff.patch`：相对当前公开源码的唯一算法差异；`AplusEnd_method.txt` 为实际编译函数。
- `*_optimizer.json`：每段入段条件、参数、success/status/message、gate、耗时。
- `*.npz`：每段含终端的 N+1 个原始 XYZ；`*_frames.csv`：29..452 的逐帧 XYZ 和有效原始球观测的投影残差。
- `endpoint_diagnostics.csv`：原始/填补标记、loss/导出端点 XYZ、终点误差、起点分叉、gate。
- `summary_all_metrics.csv`、`per_shot_all_metrics.csv`、`boundary_all_metrics.csv`：完整指标。
- `provenance.json`、`run.log`：环境、输入和已有结果保护核对、执行记录。

本实验没有真实 3D 真值；结果只检验终点观测这一因素对内部指标的作用，不能直接证明击球标签有误或三维精度改善。后续解释见同目录 `结论与逐段分析.md`。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')


class Tee:
    def __init__(self, original, stream):
        self.original=original;self.stream=stream
    def write(self, value):
        self.original.write(value);self.stream.write(value);self.stream.flush()
    def flush(self):
        self.original.flush();self.stream.flush()


def main():
    global REFERENCE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve()
    out.relative_to((ROOT/'diagnostics').resolve())
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Refusing to overwrite a nonempty experiment directory')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.log').open('w',encoding='utf-8') as log:
        oldout,olderr=sys.stdout,sys.stderr
        sys.stdout=Tee(oldout,log);sys.stderr=Tee(olderr,log)
        before=protect(args.data);start=time.perf_counter()
        stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
        try:
            prior=json.loads((CACHE/'provenance_replay.json').read_text(encoding='utf-8'))['input_and_source_hashes']
            assert all(before[k]==v for k,v in prior.items()), 'Baseline cache hashes no longer match'
            data=read_inputs(args.data)
            records=json.loads((CACHE/'original_replay_trace.json').read_text(encoding='utf-8'))[1:]
            REFERENCE=records
            assert len(records)==15 and data['fps']==30
            for name,col in [('trajectory.csv','Frame'),('hits.csv','frame'),('rally_player_bottom.csv','frame'),('rally_player_top.csv','frame')]:
                table=pd.read_csv(args.data/name)
                assert np.array_equal(table[col],np.arange(517))
            cache=np.load(CACHE/'original_replay_trace.npz')
            variants={BASE:{'shot_'+str(i):cache['trajectory_'+str(i+1)] for i in range(15)}}
            saved=pd.read_csv(args.data/'reconstructed_3d_baseline_aligned.csv').set_index('frame')
            for r in records:
                full=variants[BASE]['shot_'+str(r['shot_index'])]
                assert np.allclose(full[:-1],saved.loc[r['start']:r['end']-1,['X','Y','Z']],rtol=1e-10,atol=1e-10)
            model=RallyReconstructor(data['court3d'],data['poses'],data['trajectory'],data['hits'])
            method=make_method(out)
            minimum_checks(model,records,method,data['fps'],out)
            opt={BASE:records}
            for label,sequential in [(FROZEN,False),(SEQ,True)]:
                opt[label],variants[label]=solve(label,method,model,records,data['fps'],sequential,out)
            summaries=[];shots=[];boundaries=[];ends=[]
            for label,arrays in variants.items():
                summary,s,b=metrics(label,arrays,records,data,out)
                summary['optimizer_successes']=sum(r['success'] for r in opt[label])
                summary['optimizer_failures']=15-summary['optimizer_successes']
                summaries.append(summary);shots.append(s);boundaries.append(b)
                ends.append(endpoint_audit(label,opt[label],arrays,model,data['raw_trajectory'],data['fps']))
            sums=pd.DataFrame(summaries);sh=pd.concat(shots);bd=pd.concat(boundaries);ep=pd.concat(ends)
            assert all(sums.frames==424) and all(sums.observations==393)
            for df,name in [(sums,'summary_all_metrics'),(sh,'per_shot_all_metrics'),(bd,'boundary_all_metrics'),(ep,'endpoint_diagnostics')]:
                df.to_csv(out/(name+'.csv'),index=False)
            plots(sh,bd,ep,out);report(sums,sh,bd,ep,out)
            print(sums.to_string(index=False),flush=True)
        finally:
            after={p:sha(p) for p in before}
            changed=[p for p in before if before[p]!=after[p]]
            write_json(out/'provenance.json',dict(started_at=stamp,seconds=time.perf_counter()-start,
                executable=sys.executable,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                protected_hashes_before=before,protected_hashes_after=after,changed_protected_files=changed,
                protected_files_unchanged=not changed,script_sha256=sha(__file__),requested_optimizations=30))
            sys.stdout=oldout;sys.stderr=olderr
            if changed:
                raise RuntimeError('Protected files changed: '+str(changed))


if __name__=='__main__':
    main()
