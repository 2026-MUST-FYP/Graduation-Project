import os,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
O=Path(os.environ['GVHMR_EXT_OUT']);A=O/'analysis';font_manager.fontManager.addfont(r'C:\Windows\Fonts\msyh.ttc');plt.rcParams.update({'font.family':font_manager.FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc').get_name(),'axes.unicode_minus':False,'font.size':10})
D=json.loads((A/'temporal_statistics.json').read_text(encoding='utf-8')); colors={'near':'#117992','far':'#e47741'}
fig,ax=plt.subplots(3,1,figsize=(11,9),sharex=True)
for who in ['near','far']:
 with (A/f'{O.name}_{who}_per_frame.csv').open() as f:rows=list(csv.DictReader(f))
 x=np.array([int(r['frame']) for r in rows]);
 for axis,key,label in [(ax[0],'root_step','根平移步长'),(ax[1],'max_local_joint_acceleration','局部关节加速度最大值'),(ax[2],'mesh_local_mean_step','去根运动后平均顶点步长')]:
  y=np.array([float(r[key]) if r.get(key) else np.nan for r in rows]);axis.plot(x,y,color=colors[who],label='近端' if who=='near' else '远端',linewidth=1.5);axis.set_ylabel(label+'\n(模型单位)');axis.grid(alpha=.2)
for a in ax:a.axvspan(368,431,color='#9db6c0',alpha=.12);a.axvline(376,color=colors['near'],ls='--',alpha=.6);a.axvline(408,color=colors['far'],ls='--',alpha=.6);a.legend(frameon=False,loc='upper right')
ax[-1].set_xlabel('原视频帧号（零起始）');fig.suptitle('128 帧双人重建：时序连续性诊断',fontsize=15,fontweight='bold');fig.text(.08,.02,'阴影为旧 64 帧重叠区；K 为估算值，模型单位未验证为物理单位；局部量去除骨盆平移和根旋转。',fontsize=9,color='#596b75');fig.subplots_adjust(top=.93,bottom=.12,hspace=.25);fig.savefig(A/'temporal_comparison_128.png',dpi=220,bbox_inches='tight');fig.savefig(A/'temporal_comparison_128.svg',bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.7));x=np.arange(2);width=.34
for q,key,title in [(axs[0],'same_frame_camera_translation_difference','根平移差异'),(axs[1],'per_frame_mean_vertex_difference_root_removed','去根运动后平均顶点差异')]:
 for i,who in enumerate(['near','far']):
  d=D['overlap'][who][key];q.bar(i-.18,d['median'],.33,color=colors[who],alpha=.65);q.bar(i+.18,d['p95'],.33,color=colors[who]);q.text(i-.18,d['median'],f"{d['median']:.3f}",ha='center',va='bottom',fontsize=9);q.text(i+.18,d['p95'],f"{d['p95']:.3f}",ha='center',va='bottom',fontsize=9)
 q.set_xticks(x,['近端','远端']);q.set_title(title);q.set_ylabel('模型单位（未校准）');q.grid(axis='y',alpha=.2);q.set_axisbelow(True)
fig.text(.5,.88,'浅色：中位数  深色：P95',ha='center',va='top',fontsize=9);fig.suptitle('旧 64 帧与新 128 帧：重叠帧结果差异',fontsize=14,fontweight='bold');fig.text(.08,.02,'跟踪和图像特征随片段重新计算，因此差异不能仅归因于序列长度，也不代表准确度。',fontsize=9,color='#596b75');fig.subplots_adjust(top=.83,bottom=.2,wspace=.35);fig.savefig(A/'overlap_difference.png',dpi=220,bbox_inches='tight');fig.savefig(A/'overlap_difference.svg',bbox_inches='tight')
print('figures saved')