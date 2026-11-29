import requests,json,re,html,hashlib,time,concurrent.futures
from pathlib import Path
root=Path(r'D:\毕设\调研阶段\splm\GVHMR');dest=root/'GVHMR/inputs/checkpoints';s=requests.Session()
url='https://huggingface.co/api/models/camenduru/GVHMR/tree/main?recursive=true'
r=s.get(url,timeout=60);r.raise_for_status();files=r.json()
(root/'audit'/'mirror_tree.json').write_text(json.dumps(files,indent=2))
records=json.loads((root/'logs'/'downloaded_weights.json').read_text())
manifest=json.loads((root/'audit'/'weights_manifest.json').read_text())
def download(item):
 name=item['name']; entry=next(f for f in files if f.get('path')==name);out=dest/name;out.parent.mkdir(parents=True,exist_ok=True)
 expected=entry.get('lfs',{}).get('oid');size=entry['size']
 assert size==item['size_bytes'],(name,size,item['size_bytes'])
 url='https://huggingface.co/camenduru/GVHMR/resolve/main/'+name+'?download=true'
 print('START MIRROR',name,size,expected,flush=True)
 for attempt in range(3):
  try:
   with requests.get(url,stream=True,timeout=180) as r:
    r.raise_for_status();n=0;last=time.time();h=hashlib.sha256();partial=out.with_suffix(out.suffix+'.partial')
    with partial.open('wb') as f:
     for chunk in r.iter_content(4*1024*1024):
      f.write(chunk);h.update(chunk);n+=len(chunk)
      if time.time()-last>20: print(name,n,'/',size,flush=True);last=time.time()
   assert n==size,(name,n,size)
   assert h.hexdigest()==expected,(name,h.hexdigest(),expected)
   partial.replace(out)
   print('VERIFIED MIRROR',name,h.hexdigest(),flush=True)
   return dict(item,download_url=url,mirror_sha256=expected,sha256=h.hexdigest(),provenance_status='third_party_mirror_size_matches_official_Drive; SHA256_verified_against_mirror_LFS; official_hash_unavailable')
  except Exception as e:
   print('ERROR',name,attempt,str(e),flush=True)
   if attempt==2: return dict(item,error=str(e))
items=[i for i in manifest if i.get('file_id') and i['required_static']]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 for record in pool.map(download,items):
  records.append(record);(root/'logs'/'downloaded_weights.json').write_text(json.dumps(records,indent=2))
