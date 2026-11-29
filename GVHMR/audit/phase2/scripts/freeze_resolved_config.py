from pathlib import Path
import os,json,shutil,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from hydra import initialize_config_module,compose
from omegaconf import OmegaConf
from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # class import registers config; no instantiation
root=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');out=root/'audit/phase2/freeze/configuration';out.mkdir(exist_ok=True)
register_store_gvhmr()
for frames in [16,64]:
 for who in ['near','far']:
  with initialize_config_module(version_base='1.3',config_module='hmr4d.configs'):
   cfg=compose(config_name='demo',overrides=[f'video_name={who}','static_cam=true','preproc_batch_size=1','img_ds=1.0'])
  cfg.output_root=(root/'results'/f'clip{frames}').as_posix();cfg.video_path=(root/'inputs'/('clip_64_fullscene_lossless.mp4' if frames==64 else 'clip_16_f0368_0383_fullscene_lossless.mp4')).as_posix();cfg.intrinsics_path=(root/'inputs/intrinsics_ESTIMATED_1280x720.json').as_posix()
  (out/f'clip{frames}_{who}_resolved.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True),encoding='utf-8')
site=Path(sys.prefix)/'lib/python3.10/site-packages/ultralytics/cfg'
for rel in ['default.yaml','trackers/botsort.yaml','trackers/bytetrack.yaml']:
 dst=out/'ultralytics'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(site/rel,dst)
(out/'runtime_contract.json').write_text(json.dumps({'origin':'reconstructed configuration from saved commands/source; configuration composition only, no model instantiated','static_cam':True,'input_hw':[720,1280],'fps':30,'original_frame_start':368,'batch_size_pose_features':1,'pose_flip_test':True,'precision':'float32','img_ds':1.0,'athlete_tracks':{'near':1,'far':2},'bbox_smoothing':'two official moving-average passes, window=5','network_crops':'unchanged official ViTPose/HMR2 transforms','seed_and_CUDA_determinism':'not explicitly logged in original run; cannot promise bitwise reproducibility across driver/hardware; frozen outputs and caches are retained','completed_stages':'track once per clip; pose/features/predict/export for each player','full_K_file':'../inputs/intrinsics_ESTIMATED_1280x720.json','no_models_run_during_freeze':True},indent=2),encoding='utf-8')
print('Saved four resolved configs and installed tracker defaults; no model instantiated.')
