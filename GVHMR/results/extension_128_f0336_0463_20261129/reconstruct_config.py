from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from hydra import initialize_config_module,compose
from omegaconf import OmegaConf
from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
root=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');out=root/'results/extension_128_f0336_0463_20261129';register_store_gvhmr()
for who in ['near','far']:
 with initialize_config_module(version_base='1.3',config_module='hmr4d.configs'):
  cfg=compose(config_name='demo',overrides=[f'video_name={who}','static_cam=true','preproc_batch_size=1','img_ds=1.0'])
 cfg.output_root=out.as_posix();cfg.video_path=(out/'clip_128_fullscene_lossless.mp4').as_posix();cfg.intrinsics_path=(root/'inputs/intrinsics_ESTIMATED_1280x720.json').as_posix()
 (out/f'reconstructed_{who}_resolved.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True),encoding='utf-8')
print('Reconstructed config from source and commands, not live runtime dump; no model instantiated.')