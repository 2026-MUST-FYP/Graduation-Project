from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
rows=[]
for run in sorted((root/'results').glob('clip*')):
 for f in sorted(run.glob('metrics_*.json')):
  m=json.loads(f.read_text(encoding='utf-8')); stem=f.stem.removeprefix('metrics_')
  monpath=run/f'nvidia_smi_{stem}.json'; mon=json.loads(monpath.read_text()) if monpath.exists() else {}
  used=[]
  for sample in mon.get('samples',[]):
   for line in sample.get('gpu','').splitlines():
    try: used.append(float(line.split(',')[1].strip()))
    except (ValueError,IndexError): pass
  rows.append({'clip':run.name,'player':m['player'],'stage':m['stage'],'status':m['status'],'parameters':m.get('parameter_count'),'parameter_bytes':m.get('parameter_bytes'),'parameter_dtypes':m.get('parameter_dtypes'),'worker_seconds':m.get('elapsed_seconds'),'subprocess_seconds':mon.get('subprocess_seconds'),'model_predict_seconds':m.get('predict_seconds'),'torch_peak_allocated_MiB':m.get('peak_allocated_bytes',0)/2**20,'torch_peak_reserved_MiB':m.get('peak_reserved_bytes',0)/2**20,'whole_GPU_peak_MiB':max(used) if used else None,'nvidia_smi_samples':len(used),'cuda_free_after_MiB':m.get('free_total_after',[0,0])[0]/2**20,'cuda_total_minus_free_after_MiB':(m.get('free_total_after',[0,0])[1]-m.get('free_total_after',[0,0])[0])/2**20})
report={'units':'MiB = 2^20 bytes; nvidia-smi whole-device usage includes driver/desktop/other processes; polled with a 0.25 s sleep plus query overhead, may miss brief spikes. CUDA mem_get_info endpoint totals differ from Windows NVML on this WSL/WDDM system; preserve both, do not interpret either as an exact physical VRAM peak. PyTorch allocated/reserved are allocator peaks. https://docs.nvidia.com/cuda/wsl-user-guide/','rows':rows,'totals':{}}
for clip in sorted({r['clip'] for r in rows}):
 group=[r for r in rows if r['clip']==clip]
 report['totals'][clip]={'all_stages_success':all(r['status']=='success' for r in group),'sum_subprocess_seconds':sum(r['subprocess_seconds'] or 0 for r in group),'max_whole_GPU_MiB':max((r['whole_GPU_peak_MiB'] or 0) for r in group),'max_torch_allocated_MiB':max(r['torch_peak_allocated_MiB'] for r in group)}
(root/'audit/resource_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
lines=[report['units'],'clip | player | stage | status | params | allocated MiB | reserved MiB | whole GPU MiB | subprocess seconds']
for r in rows: lines.append(f"{r['clip']} | {r['player']} | {r['stage']} | {r['status']} | {r['parameters']} | {r['torch_peak_allocated_MiB']:.1f} | {r['torch_peak_reserved_MiB']:.1f} | {r['whole_GPU_peak_MiB']} | {r['subprocess_seconds']}")
(root/'audit/resource_summary.txt').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(report,indent=2))
