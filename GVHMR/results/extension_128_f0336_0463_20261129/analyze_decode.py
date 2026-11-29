from pathlib import Path
import json,os
O=Path(os.environ['GVHMR_EXT_OUT']); path=O/'analysis/input_event_diagnostics.json';d=json.loads(path.read_text(encoding='utf-8'));fx=1468.604736328125;out={}
for k,r in d['events'].items():
 s0,s1=r['pred_cam_before'][0],r['pred_cam_after'][0];b0,b1=r['box_xys_before'][2],r['box_xys_after'][2]
 def z(s,b):return 2*fx/(s*b)
 out[k]={'z_before':z(s0,b0),'z_after':z(s1,b1),'actual_delta':z(s1,b1)-z(s0,b0),'scale_only_holding_bbox_before':z(s1,b0)-z(s0,b0),'bbox_only_holding_scale_before':z(s0,b1)-z(s0,b0),'note':'counterfactual terms cannot simply be added exactly due to interaction; neither is proven error'}
(O/'analysis/depth_decode_counterfactual.json').write_text(json.dumps(out,indent=2),encoding='utf-8')