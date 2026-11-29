from pathlib import Path
import shutil
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');p=r/'GVHMR/tools/demo/staged_badminton.py';s=p.read_text(encoding='utf-8-sig');s=s.replace('Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))','Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")');p.write_text(s,encoding='utf-8')
p=r/'scripts/run_stages.py';s=p.read_text(encoding='utf-8-sig').replace("'--',py,'-u','-m'","'--',py,'-X','utf8','-u','-m'");p.write_text(s,encoding='utf-8')
shutil.copy2(r/'logs/clip16_near_export.log',r/'logs/failed_locale_clip16_near_export.log')
