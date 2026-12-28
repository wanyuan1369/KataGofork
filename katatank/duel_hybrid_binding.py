"""Pure metadata for one frozen movement-only ablation. No model or game imports."""
import hashlib,json
REPAIR='public-forward-physics-v3'
PARAMS={'style':'sniper','chassis':None,'timing_head_sha256':None,'fire_profile':'locked-flight-2p-v3'}
def binding(model_sha,source,style='sniper',chassis=None,timing_head_sha256=None):
    d=dict(schema='katatank-hybrid-policy-v1',model_sha256=model_sha,source_commit=source['commit'],source_tree=source['tree'],
           style=style,chassis=chassis,timing_head_sha256=timing_head_sha256,fire_profile=source['fire_profile'])
    d['policy_sha256']=hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return d
