import os,sys,json,time,random
from pathlib import Path
import numpy as np,torch
from hydra import initialize_config_module,compose
from omegaconf import OmegaConf
from hydra.utils import instantiate
from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.net_utils import detach_to_cpu
R=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');O=R/'results/sequence_length_control_64_128_20261129';OLD=R/'results/extension_128_f0336_0463_20261129';who=sys.argv[1];assert who in ('near','far')
assert (O/'input_preflight.json').is_file()
register_store_gvhmr()
with initialize_config_module(version_base='1.3',config_module='hmr4d.configs'):
 cfg=compose(config_name='demo',overrides=[f'video_name={who}','static_cam=true','preproc_batch_size=1','img_ds=1.0'])
cfg.output_root=(O/who).as_posix();cfg.video_path=(OLD/'clip_128_fullscene_lossless.mp4').as_posix();cfg.intrinsics_path=(R/'inputs/intrinsics_ESTIMATED_1280x720.json').as_posix()
(O/who/'reconstructed_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True),encoding='utf-8')
assert cfg.static_cam and cfg.img_ds==1.0 and cfg.preproc_batch_size==1 and cfg.f_mm is None and cfg.pipeline.args_denoiser3d.avgbeta
A=torch.load(O/who/'input_A64.pt',map_location='cpu');B=torch.load(O/who/'input_B128.pt',map_location='cpu')
for k in B:
 if k!='length':assert torch.equal(A[k],B[k][32:96]),k
model=instantiate(cfg.model,_recursive_=False);model.load_pretrained_model(cfg.ckpt_path);model=model.eval().cuda()
assert not model.training
summary={'player':who,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'same_model_instance':True,'precision':'float32','avgbeta':True,'static_cam':True,'predict_order':['B128','A64','B128_repeat'],'seed_each_call':20261129,'default_deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'tolerance':{'absolute':1e-5,'relative':1e-5},'runs':{}}
results={}
for label,data in [('B128',B),('A64',A),('B128_repeat',B)]:
 random.seed(20261129);np.random.seed(20261129);torch.manual_seed(20261129);torch.cuda.manual_seed_all(20261129)
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 with torch.no_grad():out=model.predict(data,static_cam=True)
 torch.cuda.synchronize();elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated();out=detach_to_cpu(out)
 for space in ['incam','global']:
  for key,value in out['smpl_params_'+space].items():assert torch.isfinite(value).all(),(space,key)
 torch.save(out,O/who/(label+'_prediction.pt'));results[label]=out;summary['runs'][label]={'predict_seconds':elapsed,'peak_allocated_bytes':peak,'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
 print(who,label,summary['runs'][label],flush=True)
def compare(x,y):
 out={}
 for space in ['incam','global']:
  for key,a in x['smpl_params_'+space].items():
   b=y['smpl_params_'+space][key];out[space+'.'+key]={'max_abs':float((a-b).abs().max()),'allclose':bool(torch.allclose(a,b,atol=1e-5,rtol=1e-5))}
 return out
summary['B_repeat_vs_B']=compare(results['B128'],results['B128_repeat'])
orig=torch.load(OLD/who/'hmr4d_results.pt',map_location='cpu');summary['B_vs_archived_128']=compare(results['B128'],orig)
summary['repeat_pass']=all(x['allclose'] for x in summary['B_repeat_vs_B'].values())
summary['archive_replay_pass']=all(x['allclose'] for x in summary['B_vs_archived_128'].values())
(O/who/'predict_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2),flush=True)
if not summary['repeat_pass']:raise RuntimeError('B repeat exceeded tolerance: do not claim controlled results')