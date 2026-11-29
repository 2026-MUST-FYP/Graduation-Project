from pathlib import Path
import requests,re,json,concurrent.futures,subprocess,urllib.request,urllib.parse
ROOT=Path(__file__).resolve().parents[1]
base='https://drive.google.com/drive/folders/'
seen=set(); items=[]
def folder(fid,parent=''):
 if fid in seen:return
 seen.add(fid)
 r=requests.get(base+fid,timeout=40);r.raise_for_status()
 (ROOT/'audit'/('drive_'+fid+'.html')).write_text(r.text,encoding='utf-8')
 m=re.search(r"window\['_DRIVE_ivd'\] = '(.*?)';",r.text)
 if not m:raise RuntimeError('No public folder listing '+fid)
 txt=re.sub(r'\\x([0-9a-fA-F]{2})',lambda m:chr(int(m.group(1),16)),m.group(1)).replace('\\/','/')
 data=json.loads(txt)
 for row in data[0]:
  name=parent+row[2]
  if row[3]=='application/vnd.google-apps.folder':folder(row[0],name+'/')
  else:items.append(dict(name=name,file_id=row[0],url='https://drive.google.com/file/d/'+row[0]+'/view',size_bytes=row[13],source='official INSTALL.md Drive folder',required_static=not name.startswith('dpvo/')))
folder('1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD')
for p in [Path(r'D:\毕设\调研阶段\splm\MUC\models\smplx\SMPLX_NEUTRAL.npz'),Path(r'D:\毕设\调研阶段\splm\DMMR\DMMR\models\smpl\SMPL_NEUTRAL.pkl')]:
 items.append(dict(name=p.name,url='https://smpl-x.is.tue.mpg.de/' if 'SMPLX' in p.name else 'https://smpl.is.tue.mpg.de/',size_bytes=p.stat().st_size,source='existing local licensed model candidate; compatibility to verify',local_path=str(p),required_static=True))
(ROOT/'audit/weights_manifest.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
for r in items: print(r['name'],r['size_bytes'],r['url'])
repo=ROOT/'GVHMR'
state=[]
for args in [['rev-parse','HEAD'],['branch','--show-current'],['status','--short'],['submodule','status']]:
 p=subprocess.run(['git']+args,cwd=repo,capture_output=True);state.append('git '+' '.join(args)+'\n'+(p.stdout+p.stderr).decode('utf-8',errors='replace'))
(ROOT/'logs/git_initial.txt').write_text('\n'.join(state),encoding='utf-8')
script='''import urllib.request,json,shutil,os
for u in ['https://conda.anaconda.org/conda-forge/linux-64/repodata.json.zst','https://download.pytorch.org/whl/cu121/torch/','https://pypi.org/simple/numpy/']:
 try:
  r=urllib.request.urlopen(urllib.request.Request(u,method='HEAD'),timeout=12);print(u,r.status)
 except Exception as e:print(type(e).__name__,str(e)[:130])
print('uid',os.getuid(),'home',os.path.expanduser('~'))
'''
p=subprocess.run(['wsl','-d','Ubuntu-22.04','--','python3','-'],input=script.encode(),capture_output=True)
text=(p.stdout+p.stderr).decode('utf-8',errors='replace');(ROOT/'logs/wsl_network.txt').write_text(text,encoding='utf-8');print(text)
