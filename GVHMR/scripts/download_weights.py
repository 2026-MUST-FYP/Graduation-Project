import requests,json,re,html,time,hashlib,shutil
from pathlib import Path
root=Path(r'D:\毕设\调研阶段\splm\GVHMR'); dest=root/'GVHMR'/'inputs'/'checkpoints'
manifest=root/'audit'/'weights_manifest.json'
items=json.loads(manifest.read_text(encoding='utf-8'))
for x in items: x['name']=x['name'].replace(r'\u003d','=')
manifest.write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
s=requests.Session()
records=[]
for prefix in ['gvhmr/','vitpose/','hmr2/']:
 item=next(x for x in items if x['name'].startswith(prefix)); out=dest/item['name'];out.parent.mkdir(parents=True,exist_ok=True)
 if not out.exists() or out.stat().st_size!=item['size_bytes']:
  for attempt in range(3):
   try:
    r=s.get('https://drive.google.com/uc',params={'export':'download','id':item['file_id']},stream=True,timeout=120);r.raise_for_status()
    if 'text/html' in r.headers.get('Content-Type',''):
     page=r.text;r.close()
     action=html.unescape(re.search(r'<form[^>]*action="([^"]+)"',page).group(1))
     params=dict(re.findall(r'name="([^"]+)" value="([^"]*)"',page))
     r=s.get(action,params=params,stream=True,timeout=180);r.raise_for_status()
    if 'text/html' in r.headers.get('Content-Type',''): raise RuntimeError('Download returned HTML: '+r.text[:300])
    partial=out.with_suffix(out.suffix+'.partial');n=0;t=time.time();last=t
    with partial.open('wb') as f:
     for chunk in r.iter_content(4*1024*1024):
      f.write(chunk);n+=len(chunk)
      if time.time()-last>20: print(item['name'],n,'/',item['size_bytes'],'bytes',flush=True);last=time.time()
    r.close()
    if n!=item['size_bytes']: raise RuntimeError(f'Size mismatch {n}')
    partial.replace(out);break
   except Exception as e:
    print('attempt',attempt+1,item['name'],repr(e),flush=True)
    if attempt==2: break
    time.sleep(3)
 if not out.exists(): continue
 h=hashlib.file_digest(out.open('rb'),'sha256').hexdigest()
 record={**item,'local_path':str(out),'sha256':h};records.append(record)
 print('VERIFIED',item['name'],out.stat().st_size,h,flush=True)
 (root/'logs'/'downloaded_weights.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
for name,source in [('smplx/SMPLX_NEUTRAL.npz',r'D:\毕设\调研阶段\splm\MUC\models\smplx\SMPLX_NEUTRAL.npz'),('smpl/SMPL_NEUTRAL.pkl',r'D:\毕设\调研阶段\splm\DMMR\DMMR\models\smpl\SMPL_NEUTRAL.pkl')]:
 target=dest/'body_models'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
 records.append({'name':name,'local_source':source,'size_bytes':target.stat().st_size,'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()})
(root/'logs'/'downloaded_weights.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
