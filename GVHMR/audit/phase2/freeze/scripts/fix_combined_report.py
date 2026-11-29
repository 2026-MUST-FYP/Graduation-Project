from pathlib import Path
p=Path(r'D:\毕设\调研阶段\splm\GVHMR\GVHMR\tools\demo\combine_badminton.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace("nv,fv=near['vertices_incam'],far['vertices_incam'];assert nv.shape==fv.shape", "nv,fv=near['vertices_incam'],far['vertices_incam'];assert nv.shape==fv.shape\n near_params=np.load(a.run_dir/'near/smplx_params_incam.npz');far_params=np.load(a.run_dir/'far/smplx_params_incam.npz')\n frame_ids=near_params['original_frame_ids'];assert np.array_equal(frame_ids,far_params['original_frame_ids'])")
s=s.replace('original frame {368+i}', 'original frame {frame_ids[i]}').replace('original_frame_ids=np.arange(n)+368', 'original_frame_ids=frame_ids')
s=s.replace("float(np.load(a.run_dir/name/'smplx_params_incam.npz')['transl'][:,2].mean())", "float(np.median(np.load(a.run_dir/name/'smplx_params_incam.npz')['transl'][:,2]))")
s=s.replace('.write_text(json.dumps(report,indent=2))', '.write_text(json.dumps(report,indent=2),encoding="utf-8")')
p.write_text(s,encoding='utf-8')
