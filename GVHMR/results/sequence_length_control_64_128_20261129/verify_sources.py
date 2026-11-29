from pathlib import Path
import os,json,hashlib
O=Path(os.environ['GVHMR_CONTROL_OUT']);P=O.parent;B=P/'extension_128_f0336_0463_20261129';I=json.loads((O/'input_preflight.json').read_text(encoding='utf-8'));F=json.loads((O/'analysis/control_verification.json').read_text());mismatch=[];checked=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
for who,vals in I['players'].items():
 for name,expect in vals['source_sha256'].items():
  p=B/who/(('preprocess/'+name) if name!='hmr4d_results.pt' else name);actual=sha(p);checked.append({'path':str(p),'expected_sha256':expect,'actual_sha256':actual,'match':actual==expect})
  if actual!=expect:mismatch.append(str(p))
# Earlier successful 64/16 inputs and results, including old 64 files, are checked against phase2 freeze manifest.
R=P.parent;frozen=json.loads((R/'audit/phase2/freeze/protected_originals_sha256.json').read_text(encoding='utf-8'));old=[]
for x in frozen:
 path=x['path'].replace('\\','/')
 if path.startswith('results/clip64/') and (path.endswith('smplx_params_incam.npz') or path.endswith('meshes_smplx.npz') or path.endswith('hmr4d_results.pt')):
  p=R.joinpath(*path.split('/'));actual=sha(p);old.append({'path':str(p),'match':actual==x['sha256']})
  if actual!=x['sha256']:mismatch.append(str(p))
result={'status':'PASS' if not mismatch and F['all_pass'] else 'REVIEW','source_128_cache_files':checked,'selected_old64_result_files':old,'changed':mismatch,'note':'selected 128 source cache and old 64 result hashes checked; no claim of rehashing every historical file after this run'}
(O/'analysis/preservation_verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(result['status'],'128 source files',len(checked),'old64 files',len(old))