from pathlib import Path
import json,hashlib,subprocess
root=Path(r'D:\毕设\调研阶段\splm\GVHMR');p=root/'audit/phase2';freeze=p/'freeze';repo=root/'GVHMR'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
original=json.loads((freeze/'protected_originals_sha256.json').read_text(encoding='utf-8'));bad=[];badcopy=[]
for x in original:
 f=root/x['path']
 if not f.exists() or sha(f)!=x['sha256']:bad.append(x['path'])
 copy=freeze/x['path']
 if not copy.exists() or sha(copy)!=x['sha256']:badcopy.append(x['path'])
weights=json.loads((freeze/'weights_sha256_recomputed.json').read_text(encoding='utf-8'));old=json.loads((freeze/'logs/downloaded_weights.json').read_text(encoding='utf-8'));oldhash={x['sha256'] for x in old}
weightchecks=[]
for x in weights:
 current=sha(Path(x['path']));weightchecks.append({'path':x['path'],'sha256':current,'matches_freeze':current==x['sha256'],'matches_phase1_download_log':current in oldhash})
src=[]
for f in (freeze/'working_source').rglob('*'):
 if f.is_file():
  rel=f.relative_to(freeze/'working_source')
  if not (repo/rel).exists() or sha(f)!=sha(repo/rel):src.append(str(rel))
patchcheck=subprocess.run(['git','apply','--reverse','--check',str(freeze/'source_changes.patch')],cwd=repo,capture_output=True,text=True,encoding='utf-8')
state=json.loads((freeze/'git_state.json').read_text(encoding='utf-8'));commit=subprocess.run(['git','rev-parse','HEAD'],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()
for expected in ['01_MESH_QUALITY_REPORT.txt','02_CAMERA_ANALYSIS.txt','03_COORDINATE_TRANSFORMS.txt','04_AB_EXPERIMENT_PLAN.txt','quality/quality_metrics.json','camera/court_correspondences_review_required.csv','freeze/configuration/clip64_near_resolved.yaml','freeze/configuration/clip64_far_resolved.yaml']:assert (p/expected).is_file(),expected
result={'protected_original_files_checked':len(original),'originals_changed':bad,'snapshot_copy_mismatch':badcopy,'source_files_changed':src,'same_git_commit':commit==state['commit'],'patch_reverse_check_exit':patchcheck.returncode,'weights':weightchecks,'inference_executed':False,'existing_results_overwritten':False,'real_camera_extrinsics_generated':False,'AB_experiment_executed':False}
assert not bad and not badcopy and not src and patchcheck.returncode==0 and result['same_git_commit'] and all(x['matches_freeze'] and x['matches_phase1_download_log'] for x in weightchecks)
result['status']='PASS'
(p/'VERIFICATION.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='weights'},indent=2))
