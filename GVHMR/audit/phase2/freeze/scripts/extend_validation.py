from pathlib import Path
p=Path(r'D:\毕设\调研阶段\splm\GVHMR\scripts\validate_artifacts.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace("report['court_alignment_completed']=False;report['status']='all checks passed'", "combined=np.load(a.run_dir/'two_players_camera_meshes.npz')\nassert combined['vertices'].shape==(n,2,10475,3) and np.isfinite(combined['vertices']).all()\nassert np.array_equal(combined['original_frame_ids'],np.arange(n)+368)\nreport['combined_videos']={}\nfor name,multiple in [('two_players_camera_overlay.mp4',1),('two_players_camera_meshes.mp4',1),('original_vs_two_meshes.mp4',2)]:\n v=meta(a.run_dir/name);expected=dict(source,width=source['width']*multiple);assert v==expected,(name,v,expected);report['combined_videos'][name]=v\nreport['court_alignment_completed']=False;report['status']='all checks passed'")
p.write_text(s,encoding='utf-8')
