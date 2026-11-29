from pathlib import Path
import os,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
O=Path(os.environ['GVHMR_CONTROL_OUT']);D=O/'analysis';font_manager.fontManager.addfont(r'C:\Windows\Fonts\msyh.ttc');plt.rcParams.update({'font.family':font_manager.FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc').get_name(),'axes.unicode_minus':False,'svg.fonttype':'none','font.size':10})
fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True);colors={'near':'#177991','far':'#e07843'}
for col,who in enumerate(['near','far']):
 with (D/f'{who}_per_frame.csv').open() as f:r=list(csv.DictReader(f))
 x=np.array([int(k['original_frame']) for k in r]);axis=axs[0,col]
 for k,c,label in [('root_dx_AminusB','#5077bc','x'),('root_dy_AminusB','#69a77f','y'),('root_dz_AminusB',colors[who],'z')]:axis.plot(x,[float(z[k]) for z in r],label=label,color=c,lw=1.7)
 axis.axhline(0,color='gray',lw=.7);axis.set_title(('近端' if who=='near' else '远端')+'运动员',fontsize=13,fontweight='bold');axis.set_ylabel('A−B 根平移\n（模型单位）');axis.legend(ncol=3,frameon=False,fontsize=8)
 axs[1,col].plot(x,[float(z['camera_mesh_mean_vertex_diff']) for z in r],color=colors[who],label='原始 A 与 B',lw=1.8);axs[1,col].plot(x,[float(z['fixed_Bshape_camera_mesh_diff']) for z in r],color='#646fa4',ls='--',label='A 几何换用 B shape',lw=1.5);axs[1,col].set_ylabel('相机系平均顶点距离\n（模型单位）');axs[1,col].legend(frameon=False,fontsize=8)
 axs[2,col].plot(x,[float(z['body_rotation_mean_deg']) for z in r],color=colors[who],label='21 关节逐帧平均');axs[2,col].set_ylabel('身体关节旋转差异\n（度）');axs[2,col].set_xlabel('原视频帧号（零起始）');axs[2,col].legend(frameon=False,fontsize=8)
for a in axs.flat:a.grid(alpha=.2)
fig.suptitle('逐帧输入一致：64 帧 A 与 128 帧 B 的重叠区差异',fontsize=15,fontweight='bold');fig.text(.07,.02,'估算 K、模型单位未标定；固定 shape 为事后几何替换，姿态和 IK 仍来自原始推理。',fontsize=9,color='#5a6c79');fig.subplots_adjust(top=.91,bottom=.12,hspace=.32,wspace=.23)
fig.savefig(D/'controlled_comparison.png',dpi=220,bbox_inches='tight');fig.savefig(D/'controlled_comparison.svg',bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
for ax,who in zip(axs,['near','far']):
 with (D/f'{who}_per_frame.csv').open() as f:r=list(csv.DictReader(f))
 x=np.array([int(k['original_frame']) for k in r]);ax.plot(x,[float(z['A_reprojection_mean_px']) for z in r],color='#177991',label='A：64 帧');ax.plot(x,[float(z['B_reprojection_mean_px']) for z in r],color='#e07843',label='B：128 帧');ax.set_title('近端' if who=='near' else '远端');ax.set_xlabel('原视频帧号（零起始）');ax.grid(alpha=.2);ax.legend(frameon=False)
axs[0].set_ylabel('相对同一 ViTPose 预测的逐帧平均残差（像素）');fig.suptitle('二维投影一致性：共同输入的 64 帧',fontsize=14,fontweight='bold');fig.text(.06,.02,'参考关键点为模型预测，不是人工真值；这不是三维重建精度。',fontsize=9,color='#5a6c79');fig.subplots_adjust(bottom=.21,top=.83,wspace=.15);fig.savefig(D/'reprojection_comparison.png',dpi=220,bbox_inches='tight');fig.savefig(D/'reprojection_comparison.svg',bbox_inches='tight')
print('saved figures')