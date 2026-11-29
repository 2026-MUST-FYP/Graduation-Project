from pathlib import Path
import json,hashlib,subprocess,shutil,datetime
root=Path(r'D:\毕设\调研阶段\splm\GVHMR');repo=root/'GVHMR';out=root/'audit/phase2';freeze=out/'freeze';freeze.mkdir(exist_ok=False)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def git(*args):return subprocess.run(['git',*args],cwd=repo,capture_output=True,check=True).stdout
state={k:git(*v).decode('utf-8').strip() for k,v in {'commit':['rev-parse','HEAD'],'branch':['branch','--show-current'],'origin':['remote','get-url','origin'],'status':['status','--short'],'submodules':['submodule','status']}.items()}
state['freeze_time']=datetime.datetime.now().astimezone().isoformat();state['no_inference_run']=True
(freeze/'git_state.json').write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf-8')
patch=git('diff','--binary')
new=git('ls-files','--others','--exclude-standard','-z').decode('utf-8').split('\0')
for rel in filter(None,new):
 x=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',rel],cwd=repo,capture_output=True);assert x.returncode in [0,1];patch+=x.stdout
(freeze/'source_changes.patch').write_bytes(patch)
subprocess.run(['git','archive','--format=tar.gz','-o',str(freeze/'official_base_commit.tar.gz'),'HEAD'],cwd=repo,check=True)
source_files=git('ls-files','-z').decode('utf-8').split('\0')+new
for rel in filter(None,source_files):
 p=repo/rel
 if p.is_file():
  dest=freeze/'working_source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for name in ['inputs','scripts','results']:
 shutil.copytree(root/name,freeze/name)
for name in ['audit','logs']:
 dest=freeze/name;dest.mkdir()
 for p in (root/name).iterdir():
  if p.is_file() and p.suffix in ['.json','.txt','.patch','.log','.csv']:shutil.copy2(p,dest/p.name)
weights=[]
for folder in [repo/'inputs/checkpoints',repo/'inputs/body_models']:
 if folder.exists():
  for p in sorted(folder.rglob('*')):
   if p.is_file():weights.append({'path':str(p),'size':p.stat().st_size,'sha256':sha(p)})
# Some body assets are under repo/inputs/checkpoints/body_models; capture all other tracked/input assets as well.
(freeze/'weights_sha256_recomputed.json').write_text(json.dumps(weights,indent=2,ensure_ascii=False),encoding='utf-8')
manifest=[]
for base in [root/'inputs',root/'results',root/'scripts']:
 for p in sorted(base.rglob('*')):
  if p.is_file():manifest.append({'path':str(p.relative_to(root)),'size':p.stat().st_size,'sha256':sha(p)})
(freeze/'protected_originals_sha256.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'source_files':len(source_files),'weight_files':len(weights),'protected_files':len(manifest),'snapshot':str(freeze)},ensure_ascii=False,indent=2))
