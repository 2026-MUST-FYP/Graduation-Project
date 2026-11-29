from pathlib import Path
import json
p=Path(r'D:\毕设\调研阶段\splm\GVHMR\scripts\summarize_resources.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace("'nvidia_smi_samples':len(used)","'nvidia_smi_samples':len(used),'cuda_free_after_MiB':m.get('free_total_after',[0,0])[0]/2**20,'cuda_total_minus_free_after_MiB':(m.get('free_total_after',[0,0])[1]-m.get('free_total_after',[0,0])[0])/2**20")
s=s.replace('sampled every ~0.25 s, may miss brief spikes','polled with a 0.25 s sleep plus query overhead, may miss brief spikes. CUDA mem_get_info endpoint totals differ from Windows NVML on this WSL/WDDM system; preserve both, do not interpret either as an exact physical VRAM peak. PyTorch allocated/reserved are allocator peaks. https://docs.nvidia.com/cuda/wsl-user-guide/')
p.write_text(s,encoding='utf-8')
