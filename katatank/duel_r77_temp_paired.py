"""Compare realized paired state/choice divergences, not counterfactual future opponent."""
import gzip,json,hashlib,sys
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]);stage=sys.argv[2];rep=json.loads((d/f'{stage}-report.json').read_text());reg=json.loads((d/'registration.json').read_text());facts=[]
def load(p):
 r=json.loads((p/'report.json').read_text());assert hashlib.sha256((p/'trace.json.gz').read_bytes()).hexdigest()==r['trace_sha'];return r,json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
for m in reg['maps']:
 for seat in (0,1):
  a,za=load(d/f"{stage}-{m['index']}-{seat}-low");b,zb=load(d/f"{stage}-{m['index']}-{seat}-schedule")
  first=None;shared=0
  for i,(x,y) in enumerate(zip(za['actual'],zb['actual'])):
   tx=za['search'][i];ty=zb['search'][i]
   assert tx['root_sha']==ty['root_sha']
   assert tx['joint']==ty['joint'] and tx['behavior_weights']==ty['behavior_weights'] and tx['behavior_u']==ty['behavior_u'] and x['hint']==y['hint']
   if x['chosen']!=y['chosen']:
    first=dict(tick=x['tick'],state_sha=tx['root_sha'],hint=x['hint'],low_chosen=x['chosen'],schedule_chosen=y['chosen'],low_temp=x['behavior_temperature'],schedule_temp=y['behavior_temperature'],u=tx['behavior_u'],low_probability_of_schedule_choice=tx['behavior_prob'][y['chosen']],schedule_probability_of_schedule_choice=ty['behavior_prob'][y['chosen']],low_after=x['after_state_sha'],schedule_after=y['after_state_sha']);break
   assert x['after_state_sha']==y['after_state_sha'];shared+=1
  facts.append(dict(map=m['map_sha'],seat=seat,shared_decisions=shared,first_divergence=first,low=dict(hits=a['hits'],windows=a['windows'],injuries=a['injuries'],nonhint=a['alternatives_chosen'],nonhint_probability_sum=a['nonhint_probability_sum']),schedule=dict(hits=b['hits'],windows=b['windows'],injuries=b['injuries'],nonhint=b['alternatives_chosen'],nonhint_probability_sum=b['nonhint_probability_sum'])))
o=dict(report_sha=hashlib.sha256((d/f'{stage}-report.json').read_bytes()).hexdigest(),facts=facts,scope='Pairwise exact state and visit distribution equality until first differing sample, real subsequent trajectories diverge; not a fixed future counterfactual or proof alternative action caused every later hit.')
(d/f'{stage}-paired.json').write_text(json.dumps(o,indent=2));print('paired first divergences',sum(x['first_divergence'] is not None for x in facts),'shared decisions',sum(x['shared_decisions'] for x in facts))
