"""Combine two tracks only in their common camera frame, never independent global frames."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
import cv2
from hmr4d.utils.vis.renderer import Renderer
from hmr4d.utils.video_io_utils import get_video_reader,get_writer,get_video_lwh

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--video',required=True);a=p.parse_args()
 start=time.perf_counter();torch.cuda.init();torch.cuda.reset_peak_memory_stats()
 near=np.load(a.run_dir/'near/meshes_smplx.npz');far=np.load(a.run_dir/'far/meshes_smplx.npz')
 assert np.array_equal(near['K_fullimg'],far['K_fullimg']);assert np.array_equal(near['faces'],far['faces'])
 nv,fv=near['vertices_incam'],far['vertices_incam'];assert nv.shape==fv.shape
 near_params=np.load(a.run_dir/'near/smplx_params_incam.npz');far_params=np.load(a.run_dir/'far/smplx_params_incam.npz')
 frame_ids=near_params['original_frame_ids'];assert np.array_equal(frame_ids,far_params['original_frame_ids'])
 n,w,h=get_video_lwh(a.video);assert n==len(nv)
 vertices=np.concatenate([nv,fv],axis=1);faces=np.concatenate([near['faces'],near['faces']+nv.shape[1]])
 colors=torch.cat([torch.tensor([.9,.35,.15]).expand(nv.shape[1],3),torch.tensor([.1,.65,.95]).expand(fv.shape[1],3)])[None].cuda()
 renderer=Renderer(w,h,faces=faces,K=torch.from_numpy(near['K_fullimg'][0]).cuda(),bin_size=0)
 reader=get_video_reader(a.video);overlay_writer=get_writer(str(a.run_dir/'two_players_camera_overlay.mp4'),fps=30,crf=17)
 white_writer=get_writer(str(a.run_dir/'two_players_camera_meshes.mp4'),fps=30,crf=17)
 compare_writer=get_writer(str(a.run_dir/'original_vs_two_meshes.mp4'),fps=30,crf=17)
 for i,image in enumerate(reader):
  mesh=torch.from_numpy(vertices[i]).cuda();overlay=renderer.render_mesh(mesh,image,colors=colors);white=renderer.render_mesh(mesh,colors=colors)
  text=f'NON_CALIBRATED | shared camera frame | original frame {frame_ids[i]}'
  cv2.putText(overlay,text,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
  cv2.putText(white,text,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
  overlay_writer.write_frame(overlay);white_writer.write_frame(white);compare_writer.write_frame(np.concatenate([image,overlay],axis=1))
  if i in [0,2,n//2,n-1]:cv2.imwrite(str(a.run_dir/f'two_players_{i:04d}.jpg'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
 for writer in [overlay_writer,white_writer,compare_writer]:writer.close()
 reader.close()
 np.savez_compressed(a.run_dir/'two_players_camera_meshes.npz',vertices=np.stack([nv,fv],axis=1),faces=near['faces'],K_fullimg=near['K_fullimg'],original_frame_ids=frame_ids,player_names=np.array(['near','far']))
 report={'status':'success','frame_count':n,'same_K':True,'same_frame_indices':True,'same_camera_axes':True,'court_alignment_completed':False,'relative_metric_depth_validated':False,'global_outputs_merged':False,'camera_root_depth_median':{name:float(np.median(np.load(a.run_dir/name/'smplx_params_incam.npz')['transl'][:,2])) for name in ['near','far']},'elapsed_seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
 (a.run_dir/'combined_coordinate_check.json').write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=='__main__':main()
