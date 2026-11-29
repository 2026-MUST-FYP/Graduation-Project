from pathlib import Path
r=Path(r'D:\毕设\调研阶段\splm\GVHMR\GVHMR')
p=r/'hmr4d/utils/preproc/vitpose.py';s=p.read_text();s=s.replace('def extract(self, video_path, bbx_xys, img_ds=0.5):','def extract(self, video_path, bbx_xys, img_ds=0.5, batch_size=16):').replace('        batch_size = 16\n','        if batch_size < 1:\n            raise ValueError("batch_size must be positive")\n');p.write_text(s)
p=r/'hmr4d/utils/preproc/vitfeat_extractor.py';s=p.read_text();s=s.replace('def extract_video_features(self, video_path, bbx_xys, img_ds=0.5):','def extract_video_features(self, video_path, bbx_xys, img_ds=0.5, batch_size=16):').replace('        imgs = imgs.cuda()\n        batch_size = 16  # 5GB GPU memory, occupies all CUDA cores of 3090\n','        if batch_size < 1:\n            raise ValueError("batch_size must be positive")\n        # Keep sequence on CPU; only the current microbatch occupies VRAM.\n').replace('imgs_batch = imgs[j : j + batch_size]','imgs_batch = imgs[j : j + batch_size].cuda()');p.write_text(s)
p=r/'hmr4d/utils/geo/hmr_cam.py';s=p.read_text()
old='''    fl = K_fullimg[..., 0, 0].unsqueeze(-1)
    icx = K_fullimg[..., 0, 2]
    icy = K_fullimg[..., 1, 2]

    cx, cy, b = bbx_xys[..., 0], bbx_xys[..., 1], bbx_xys[..., 2]
    bbox_info = torch.stack([cx - icx, cy - icy, b], dim=-1)
    bbox_info = bbox_info / fl
    return bbox_info'''
new='''    # Original BEDLAM condition is [center ray x, center ray y, box/fx].
    # Use the full pinhole matrix for the ray, including fy and skew.
    center_h = torch.cat((bbx_xys[..., :2], torch.ones_like(bbx_xys[..., 2:])), -1)
    ray = torch.linalg.solve(K_fullimg, center_h.unsqueeze(-1)).squeeze(-1)
    return torch.cat((ray[..., :2] / ray[..., 2:],
                      bbx_xys[..., 2:] / K_fullimg[..., 0, 0, None]), -1)'''
assert old in s;s=s.replace(old,new)
start=s.index('    icx = K_fullimg[..., 0, 2]',s.index('def compute_transl_full_cam'))
end=s.index('\n    return cam_t',start)
s=s[:start]+'''    sb = s * bbx_xys[..., 2]
    tz = 2 * focal_length / (sb + 1e-9)
    center_h = torch.cat((bbx_xys[..., :2], torch.ones_like(bbx_xys[..., 2:])), -1)
    ray = torch.linalg.solve(K_fullimg, center_h.unsqueeze(-1)).squeeze(-1)
    ray = ray / ray[..., 2:]
    # tx/ty are camera-space offsets from the bounding-box center ray.
    cam_t = ray * tz[..., None] + torch.stack([tx, ty, torch.zeros_like(tx)], -1)
''' + s[end:]
start=s.index('    cx = K_fullimg[..., 0, 2]',s.index('def get_a_pred_cam'))
end=s.index('    gt_pred_cam =',start)
s=s[:start]+'''    center_h = torch.cat((bbx_xys[..., :2], torch.ones_like(bbx_xys[..., 2:])), -1)
    ray = torch.linalg.solve(K_fullimg, center_h.unsqueeze(-1)).squeeze(-1)
    ray = ray / ray[..., 2:]
    gt_s = 2 * f / (transl[..., 2] * bbx_xys[..., 2])
    gt_x = transl[..., 0] - transl[..., 2] * ray[..., 0]
    gt_y = transl[..., 1] - transl[..., 2] * ray[..., 1]
''' + s[end:]
p.write_text(s)
print('Patched batch control and full-K geometric helpers; network structure and weights unchanged.')
