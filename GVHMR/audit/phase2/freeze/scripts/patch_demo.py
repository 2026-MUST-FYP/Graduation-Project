from pathlib import Path
r=Path(r'D:\毕设\调研阶段\splm\GVHMR\GVHMR');p=r/'tools/demo/demo.py';s=p.read_text()
s=s.replace('import argparse\n','import argparse\nimport json\nimport shutil\nfrom hmr4d.utils.geo.intrinsics_io import load_intrinsics\n')
s=s.replace('    args = parser.parse_args()','''    parser.add_argument("--intrinsics", type=str, help="Full pinhole K JSON with image_size and provenance")
    parser.add_argument("--preproc-batch-size", type=int, default=16)
    parser.add_argument("--img-ds", type=float, default=0.5)
    args = parser.parse_args()
    if args.intrinsics and args.f_mm is not None:
        parser.error("--intrinsics and --f_mm are mutually exclusive")
    if args.intrinsics and not args.static_cam:
        parser.error("The full-K adapter currently supports static-camera inference only")''')
s=s.replace('        # Allow to change output root','''        if args.intrinsics:
            overrides.append(f"intrinsics_path={Path(args.intrinsics).resolve().as_posix()}")
        overrides += [f"preproc_batch_size={args.preproc_batch_size}", f"img_ds={args.img_ds}"]

        # Allow to change output root''')
start=s.index('    if not Path(cfg.video_path).exists()');end=s.index('\n    return cfg',start)
s=s[:start]+'''    if video_path.resolve() != Path(cfg.video_path).resolve():
        shutil.copy2(video_path, cfg.video_path)  # preserve resolution, codec and frame rate
''' + s[end:]
s=s.replace('vitpose_extractor.extract(video_path, bbx_xys)','vitpose_extractor.extract(video_path, bbx_xys, img_ds=cfg.img_ds, batch_size=cfg.preproc_batch_size)')
s=s.replace('extractor.extract_video_features(video_path, bbx_xys)','extractor.extract_video_features(video_path, bbx_xys, img_ds=cfg.img_ds, batch_size=cfg.preproc_batch_size)')
s=s.replace('''    if cfg.f_mm is not None:
        K_fullimg = create_camera_sensor''','''    if cfg.get("intrinsics_path"):
        K, metadata = load_intrinsics(cfg.intrinsics_path, width, height)
        K_fullimg = K.repeat(length, 1, 1)
    elif cfg.f_mm is not None:
        metadata = {"calibrated_experiment": False, "source": "f_mm approximation", "f_mm": cfg.f_mm}
        K_fullimg = create_camera_sensor''')
s=s.replace('''    else:
        K_fullimg = estimate_K(width, height).repeat(length, 1, 1)

    data =''','''    else:
        metadata = {"calibrated_experiment": False, "source": "official estimate_K image diagonal", "status": "NON_CALIBRATED"}
        K_fullimg = estimate_K(width, height).repeat(length, 1, 1)
    metadata["K_fullimg"] = K_fullimg[0].tolist()
    metadata["actual_image_size"] = [width, height]
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.output_dir) / "intrinsics_used.json").write_text(json.dumps(metadata, indent=2))

    data =''')
p.write_text(s)
p=r/'hmr4d/configs/demo.yaml';s=p.read_text();s += '\n# Explicit intrinsics and batching, retaining official defaults.\nintrinsics_path: null\npreproc_batch_size: 16\nimg_ds: 0.5\n';p.write_text(s)
print('Added full K interface and camera provenance.')
