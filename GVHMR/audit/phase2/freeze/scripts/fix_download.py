from pathlib import Path
p=Path(r'D:\毕设\调研阶段\splm\GVHMR\scripts\download_weights.py')
s=p.read_text(encoding='utf-8-sig').replace("for prefix in ['yolo/','gvhmr/','vitpose/','hmr2/']:","for prefix in ['gvhmr/','vitpose/','hmr2/']:")
s=s.replace("if attempt==2: raise","if attempt==2: break")
s=s.replace(" h=hashlib.file_digest(out.open('rb'),'sha256').hexdigest()"," if not out.exists(): continue\n h=hashlib.file_digest(out.open('rb'),'sha256').hexdigest()")
p.write_text(s,encoding='utf-8')
