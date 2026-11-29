import os, json, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(os.environ['GVHMR_FIGURES_DIR']); root=out.parents[2]; phase=out.parent
font_manager.fontManager.addfont(r'C:\Windows\Fonts\msyh.ttc')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc').get_name(), 'axes.unicode_minus':False, 'svg.fonttype':'none', 'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'savefig.facecolor':'white'})
near='#16718A'; far='#E8814E'; ink='#243746'; muted='#617280'
resources=json.loads((root/'audit/resource_summary.json').read_text(encoding='utf-8-sig'))['rows']
rows=[r for r in resources if r['clip']=='clip64' and r['status']=='success']
tracking=json.loads((root/'results/clip64/tracking_summary.json').read_text(encoding='utf-8-sig'))
metrics=json.loads((phase/'quality/quality_metrics.json').read_text(encoding='utf-8-sig'))
series={}
for who in ['near','far']:
 with (phase/f'quality/{who}_per_frame.csv').open(encoding='utf-8-sig',newline='') as f: series[who]=list(csv.DictReader(f))
def save(fig,stem):
 fig.savefig(out/(stem+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(stem+'.svg'),bbox_inches='tight');plt.close(fig)
def footer(fig,s): fig.text(.06,.025,s,ha='left',va='bottom',fontsize=8,color=muted)

# Tracking detection box distributions: raw min/median/max, no fabricated IQR.
fig,ax=plt.subplots(figsize=(8.2,4.7),layout=None)
for y,who,col,label in [(1,'near',near,'近端运动员'),(0,'far',far,'远端运动员')]:
 lo,med,hi=tracking['players'][who]['raw_bbox_height_min_median_max']
 ax.plot([lo,hi],[y,y],lw=7,color=col,alpha=.7,solid_capstyle='round');ax.scatter([med],[y],s=85,color=col,edgecolor='white',linewidth=1.5,zorder=3)
 for x,t,dy in [(lo,f'{lo:.1f}',-.19),(med,f'{med:.1f}',.18),(hi,f'{hi:.1f}',-.19)]:ax.text(x,y+dy,t,ha='center',va='center',fontsize=9)
 ax.text(260,y,'检测 64/64 帧\n选中 ID 无变化',va='center',fontsize=9,color=ink)
ax.set_yticks([1,0],['近端','远端']);ax.set_xlim(105,325);ax.set_ylim(-.6,1.6);ax.set_xlabel('原图检测框高度（像素）');ax.set_title('两名运动员的检测框尺寸与跟踪覆盖',loc='left',fontweight='bold',fontsize=14,pad=16);ax.grid(axis='x',alpha=.18);fig.subplots_adjust(left=.12,right=.96,top=.82,bottom=.23)
footer(fig,'线段：最小–最大值；圆点：中位数。64 帧、1280×720；ID 不变不单独证明身份完全正确。')
save(fig,'01_tracking_coverage')

# Measured allocator peaks and NVML sampled total, separate series.
fig,ax=plt.subplots(figsize=(8.5,5.1)); stages=[('track','YOLOv8x'),('pose','ViTPose-H'),('features','HMR2.0 特征'),('predict','GVHMR')]; y=np.arange(4)
torchv=[max(r['torch_peak_allocated_MiB'] for r in rows if r['stage']==s) for s,_ in stages];nv=[max(r['whole_GPU_peak_MiB'] for r in rows if r['stage']==s) for s,_ in stages]
ax.barh(y-.19,torchv,.34,color=near,label='PyTorch allocated 峰值');ax.barh(y+.19,nv,.34,color=far,label='nvidia-smi 设备用量采样峰值')
for i,(a,b) in enumerate(zip(torchv,nv)):
 ax.text(a+32,i-.19,f'{a:.0f}',va='center',fontsize=9);ax.text(b+32,i+.19,f'{b:.0f}',va='center',fontsize=9)
ax.set_yticks(y,[s[1] for s in stages]);ax.invert_yaxis();ax.set_xlim(0,3350);ax.set_xlabel('显存（MiB）');ax.set_title('64 帧实验：分阶段显存用量',loc='left',fontweight='bold',fontsize=14,pad=15);ax.legend(loc='lower right',frameon=False,fontsize=9);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);fig.subplots_adjust(left=.17,right=.97,top=.86,bottom=.21)
footer(fig,'分进程、FP32、batch=1；采样值可能遗漏短时峰值，两种统计口径不同，不能相加。')
save(fig,'02_gpu_memory')

# Sum subprocess times per stage; time spent includes loading, not model alone.
fig,ax=plt.subplots(figsize=(8.5,4.9));stages=[('track','共享跟踪'),('pose','ViTPose'),('features','HMR2.0 特征'),('predict','GVHMR 预测'),('export','导出')];cols=[near,far,'#788EC3','#72A678','#B68C55'];times=[sum(r['subprocess_seconds'] for r in rows if r['stage']==s) for s,_ in stages]
left=0
for (_,label),t,c in zip(stages,times,cols):
 ax.barh([0],[t],left=left,color=c,height=.42,label=label);ax.text(left+t/2,0,f'{t:.1f}秒',ha='center',va='center',color='white',fontsize=9,fontweight='bold');left+=t
ax.text(left,0.43,f'阶段合计 {left:.2f} 秒',ha='right',color=ink,fontweight='bold');ax.set_xlim(0,380);ax.set_ylim(-.6,.8);ax.set_yticks([]);ax.set_xlabel('子进程耗时（秒）');ax.set_title('64 帧双人实验：各阶段耗时',loc='left',fontweight='bold',fontsize=14,pad=15);ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,-.43),frameon=False,fontsize=9);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);fig.subplots_adjust(left=.08,right=.96,top=.84,bottom=.36)
footer(fig,'包含模型加载及逐人导出；双人视频合成另约 59.73 秒。单次记录，不代表实时性能。')
save(fig,'03_stage_time')

# Temporal diagnostics and predicted-reference reprojection, avoiding claims of ground truth.
fig,axs=plt.subplots(2,1,figsize=(9,6.3),sharex=True)
for who,col,label in [('near',near,'近端'),('far',far,'远端')]:
 d=series[who];x=np.array([int(r['original_frame']) for r in d]);step=np.array([float(r['root_step']) if r['root_step'] else np.nan for r in d]);err=np.array([float(r['reprojection_mean_px']) if r['reprojection_mean_px'] else np.nan for r in d]);axs[0].plot(x,step,color=col,lw=1.8,label=label);axs[1].plot(x,err,color=col,lw=1.8,label=label)
for x,who,col in [(376,'near',near),(408,'far',far)]:
 d=series[who];val=float(next(r['root_step'] for r in d if int(r['original_frame'])==x));axs[0].scatter(x,val,color=col,s=30,zorder=5);axs[0].annotate(f'{x-1}→{x}: {val:.3f}',(x,val),xytext=(0,10),textcoords='offset points',ha='center',fontsize=8,color=col)
axs[0].set_ylabel('根平移步长\n（模型米 / 帧）');axs[1].set_ylabel('相对预测关键点的\n平均投影残差（px）');axs[1].set_xlabel('原视频帧号（零起始）');axs[0].set_title('64 帧实验：根平移与二维投影一致性',loc='left',fontweight='bold',fontsize=14,pad=14)
for ax in axs:ax.grid(alpha=.2);ax.legend(frameon=False,loc='upper right',ncol=2);ax.set_xlim(368,431)
fig.subplots_adjust(left=.13,right=.97,top=.88,bottom=.18,hspace=.30)
footer(fig,'K 为分辨率估算值；模型米未经物理验证。二维参照为 ViTPose 预测，并非人工真值。')
save(fig,'04_temporal_quality')
print('saved',len(list(out.glob('*.png'))),'PNG and',len(list(out.glob('*.svg'))),'SVG; stage sum',sum(times))