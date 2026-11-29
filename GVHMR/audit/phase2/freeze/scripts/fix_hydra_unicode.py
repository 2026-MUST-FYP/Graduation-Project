from pathlib import Path
import shutil
r=Path(r'D:\毕设\调研阶段\splm\GVHMR')
for rel in ['logs/clip16_near_predict.log','results/clip16/metrics_near_predict.json','results/clip16/nvidia_smi_near_predict.json']:
 p=r/rel
 if p.exists():shutil.copy2(p,r/'logs'/('failed_hydra_'+p.name))
p=r/'GVHMR/tools/demo/staged_badminton.py';s=p.read_text(encoding='utf-8-sig');s=s.replace("f'video_name={args.player}',f'output_root={args.run_dir.as_posix()}',","f'video_name={args.player}',");s=s.replace('    cfg.video_path=args.video','    cfg.output_root=args.run_dir.as_posix()  # assign paths directly: Hydra override lexer rejects unquoted Unicode\n    cfg.video_path=args.video');p.write_text(s,encoding='utf-8')
p=r/'GVHMR/tools/demo/demo.py';s=p.read_text(encoding='utf-8-sig')
s=s.replace('''        if args.intrinsics:
            overrides.append(f"intrinsics_path={Path(args.intrinsics).resolve().as_posix()}")
''','')
s=s.replace('''        if args.output_root is not None:
            overrides.append(f"output_root={args.output_root}")
''','')
s=s.replace('''        cfg = compose(config_name="demo", overrides=overrides)
''','''        cfg = compose(config_name="demo", overrides=overrides)
        # Direct assignment supports Unicode paths without override-grammar escaping.
        if args.output_root is not None:
            cfg.output_root = args.output_root
        if args.intrinsics:
            cfg.intrinsics_path = Path(args.intrinsics).resolve().as_posix()
''');p.write_text(s,encoding='utf-8')
