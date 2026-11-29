from pathlib import Path
import os,hashlib,json,subprocess
O=Path(os.environ['GVHMR_EXT_OUT']);root=O.parent.parent;F=root/'audit/phase2/freeze';repo=root/'GVHMR'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
original=json.loads((F/'protected_originals_sha256.json').read_text());bad=[]
for x in original:
 p=root/x['path'];
 if not p.is_file() or sha(p)!=x['sha256']:bad.append(x['path'])
src=[];n=0
for p in (F/'working_source').rglob('*'):
 if p.is_file():
  n+=1;r=p.relative_to(F/'working_source');q=repo/r
  if not q.is_file() or sha(p)!=sha(q):src.append(str(r))
w=json.loads((F/'weights_sha256_recomputed.json').read_text());weights=[]
for x in w:
 p=Path(x['path']);v=sha(p);weights.append({'path':str(p),'sha256':v,'matches_before':v==x['sha256']})
cmd=['git','-c','safe.directory='+repo.as_posix(),'-C',str(repo),'rev-parse','HEAD'];proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');state=json.loads((F/'git_state.json').read_text());result={'original_count':len(original),'originals_changed':bad,'frozen_source_file_count':n,'source_files_changed':src,'weights':weights,'git_commit':proc.stdout.strip(),'git_error':proc.stderr.strip(),'expected_commit':state['commit'],'input_clip_sha256':sha(O/'clip_128_fullscene_lossless.mp4'),'status':'PASS' if not bad and not src and all(x['matches_before'] for x in weights) and proc.stdout.strip()==state['commit'] else 'REVIEW'}
(O/'analysis/preservation_check.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='weights'},indent=2,ensure_ascii=False))