from pathlib import Path
import os,json,hashlib
O=Path(os.environ['GVHMR_EXT_OUT']);res={}
for person in ['near','far']:
 res[person]={}
 for space in ['incam','global']:
  files=sorted((O/person/f'obj_{space}').glob('*.obj'));bad=[]
  for f in files:
   v=fac=0
   with f.open(encoding='utf-8') as stream:
    for line in stream:
     if line.startswith('v '):v+=1
     elif line.startswith('f '):fac+=1
   if v!=10475 or fac!=20908:bad.append({'file':f.name,'vertices':v,'faces':fac})
  expected=[f'frame_{i:04d}.obj' for i in range(336,464)]
  res[person][space]={'count':len(files),'expected_names':bool([x.name for x in files]==expected),'bad':bad}
(O/'analysis/obj_verification.json').write_text(json.dumps(res,indent=2),encoding='utf-8');print(json.dumps(res,indent=2))