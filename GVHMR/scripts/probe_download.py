import requests,json,re,html,time,hashlib
from pathlib import Path
from urllib.parse import urljoin
root=Path(r'D:\毕设\调研阶段\splm\GVHMR'); dest=root/'GVHMR'/'inputs'/'checkpoints'
items=json.loads((root/'audit'/'weights_manifest.json').read_text(encoding='utf-8'))
print(type(items),flush=True)
print(str(items)[:1500],flush=True)
s=requests.Session()
r=s.get('https://drive.google.com/uc',params={'export':'download','id':'1c9iCeKFN4Kr6cMPJ9Ss6Jdc3SZFnO5NP'},stream=True,timeout=90)
print(r.status_code,r.url,r.headers.get('Content-Type'),r.headers.get('Content-Length'),flush=True)
if 'text/html' in r.headers.get('Content-Type',''): print(r.text[:6000],flush=True)
r.close()
