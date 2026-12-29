"""Read-only strict paired report; does not open any map or run a game."""
import argparse,json,pathlib,collections,hashlib
P=pathlib.Path
rd=lambda p:json.loads(p.read_bytes())
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def need(x,m):
 if not x:raise ValueError(m)
def main(freeze,auth,out):
 fr=rd(freeze);a=rd(auth);need(a['approved_to_run'] and a['freeze_sha']==H(freeze),'exact authorized freeze')
 keys=fr['keys'];need(len(keys)==48 and keys==[dict(index=i,seat=s,arm=k) for i in range(8) for s in (0,1) for k in ('P1','P2','P2R')],'fixed keys')
 results={};stats={}
 for k in keys:
  i,s,arm=k['index'],k['seat'],k['arm'];d=out/f'{i}-{s}-{arm}';p=d/'result.json';need(p.exists(),'missing result '+str(k));q=rd(p);need(q['key']==k and q['freeze_sha']==H(freeze) and q['authorization_sha']==H(auth) and q['source']==fr['source'] and q['model']==fr['models'][arm] and H(d/'trace.jsonl')==q['trace_sha'],'bound result '+str(k))
  rows=[json.loads(l) for l in (d/'trace.jsonl').open()]
  applied=[x for x in rows if x['applied']];need(len(applied)==q['steps'] and all(x['invalid'] is None and all(v<=100 for v in x['ms']) for x in applied),'applied only timely')
  need(not rows or all(x['applied'] for x in rows[:-1]),'no hidden partial')
  need(all(y['before_sha']==x['after_sha'] for x,y in zip(applied,applied[1:])),'trace state chain')
  need(q['valid']==(q['terminal'] and q['invalid'] is None and all(v<=100 for v in q['peaks_ms'])),'strict gate')
  if q['valid']:need(q['score'] in (0,50,100) and q['points'][s]==q['score'] and q['points'][0]+q['points'][1]==100 and q['terminal_sha']==applied[-1]['after_sha'],'valid terminal result')
  else:need(q['score'] is None and not q['active_clean_win'],'invalid no win')
  results[i,s,arm]=q
 for arm in ('P1','P2','P2R'):
  rs=[results[i,s,arm] for i in range(8) for s in (0,1)]
  valid=[x for x in rs if x['valid']]
  stats[arm]=dict(registered=16,valid=len(valid),invalid=16-len(valid),WDL=[sum(x['score']==v for x in valid) for v in (100,50,0)],strict_active_clean=sum(x['active_clean_win'] for x in valid),all_partial_shots=sum(x['shots'][x['key']['seat']] for x in rs),all_partial_hits=sum(x['hits'][x['key']['seat']] for x in rs),all_partial_self_hits=sum(x['self_hits'][x['key']['seat']] for x in rs),valid_only_hits=sum(x['hits'][x['key']['seat']] for x in valid),valid_only_self_hits=sum(x['self_hits'][x['key']['seat']] for x in valid),valid_only_windows=sum(x['own_fire_windows'] for x in valid),invalid_reasons=dict(collections.Counter(x['invalid']['reason'] for x in rs if not x['valid'] and x['invalid'])),peaks=[max(x['peaks_ms'][j] for x in rs) for j in (0,1)])
 comparisons={}
 for arm in ('P2','P2R'):
  both=[];improved=declined=ties=0;new_active=lost_active=0
  for i in range(8):
   for s in (0,1):
    p,q=results[i,s,'P1'],results[i,s,arm];need(p['map_sha']==q['map_sha'],'same-map pairing')
    if p['valid'] and q['valid']:
     both.append([i,s]);improved+=q['score']>p['score'];declined+=q['score']<p['score'];ties+=q['score']==p['score'];new_active+=q['active_clean_win'] and not p['active_clean_win'];lost_active+=p['active_clean_win'] and not q['active_clean_win']
  comparisons['P1_vs_'+arm]=dict(paired_valid=len(both),both=both,improved=improved,declined=declined,ties=ties,new_active=new_active,lost_active=lost_active)
 return dict(scope='Strict local self-authored old37 raw response, fixed 48; no Baby/official or deployment claim',freeze_sha=H(freeze),auth_sha=H(auth),stats=stats,comparisons=comparisons,may_promote=False,reason='Requires independent original-C entire trace audit and explicit later strength decision; small developer roster alone cannot establish robust improvement.')
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--freeze',required=True,type=P);q.add_argument('--auth',required=True,type=P);q.add_argument('--out',required=True,type=P);args=q.parse_args();print(json.dumps(main(args.freeze,args.auth,args.out),indent=2))
