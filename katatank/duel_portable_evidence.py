"""Read-only local provenance audit for paired actual exported-file matches.
The offline game audit replay is done by duel_single_live; a SHA or timing smoke
is not an independent tournament result. No upload, simulator, or model import.
"""
import argparse,collections,hashlib,json
from pathlib import Path
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def D(p):return json.loads(p.read_bytes())
def require(v,msg):
 if not v:raise ValueError(msg)
BABY='99c2c81687f6c31e9419e709ab819dd714e1286a7394c6cd29970ea05cdb2887'
ELF='078d874665466ab721735fda1f62ab277403e77af1987721c0b4041bbc60fe52'
def scope_gate(scopes):
 n=scopes['standard-development'];c=scopes['synthetic-near']
 return dict(standard_wins=n.get('win',0),course_wins=c.get('win',0),formal_blind_games=0,release='BLOCKED',next=[k for k,x in [('PERFORMANCE',n.get('invalid',0)+c.get('invalid',0)>0),('SELF_HIT',n.get('self_hits',0)+c.get('self_hits',0)>0),('CREATE_BEFORE_DAMAGE_WINDOW',n['windows']==0),('DEPLOYED_GAME_FIRE',n['shots']==0),('NATIVE_WINS',n.get('win',0)<16)] if x],limits='Unchanged known development maps; no independent blind or official sandbox, and no universal guarantee.')
def verify(plan,agent,folders):
 from katatank.duel_development_roster import require as roster
 plan=Path(plan);p=D(plan);p_sha=digest(plan);agent=Path(agent);a_sha=digest(agent)
 require(p['agent_sha256']==a_sha and p['agent_bytes']==agent.stat().st_size and p['planned_games']==18 and p['seats']==[0,1],'export/prereg mismatch')
 expected={(z['scope'],z['index'],z['map'],z['setup'],z['seed'],s) for z in p['items'] for s in (0,1)};require(len(expected)==18,'roster')
 actual=set();normal=[];c={t:collections.Counter() for t in ('standard-development','synthetic-near')};evidence={};timeout=[];wall=[];prep=[];battle=[];rss=[];ready=[]
 for folder in map(Path,folders):
  report=folder/'report.json'
  for row in D(report):
   q=row['result'];u=row['audit'];s=q['seat'];sc=q['scope'];key=sc,q['index'],q['map_sha256'],q['setup_sha256'],q['seed'],s
   require(key in expected and key not in actual and sc in c,'wrong/duplicate entry');actual.add(key)
   require(row['path']==sc+'-'+str(q['index'])+'-'+str(s),'entry path')
   b=folder/row['path'];ev={x:digest(b/(x+'.json')) for x in ('audit','result','tape','timings')};require(D(b/'audit.json')==u and D(b/'result.json')==q,'wrapper differs')
   require(ev['tape']==q['tape_sha256'] and ev['timings']==q['timing_sha256'] and q['prereg_sha256']==p_sha and q['source']==p['source'] and not q['source']['dirty'],'evidence binding')
   require(q['agent_sha256']==q['single_import']['agent_sha256']==a_sha and q['single_import']['as_limit']==[512<<20,512<<20],'executed agent/memory')
   o=q['opponent'];require((o['file'],o['library'],o['budget_ms'],o['native'],o['clock'])==(BABY,ELF,15.,True,True),'opponent integrity')
   timing=D(b/'timings.json');tape=D(b/'tape.json')
   own=[z for z in timing if z['seat']==s];wall.extend(z['wall_ms'] for z in own);prep.append(q['single_first_preparation_ms']);battle.append(q['single_first_battle_ms']);rss.append(q['single_max_rss_kib']);ready.append(q['single_initial_wall_ms'])
   require(q['single_initial_wall_ms']<=20000 and q['opponent_initial_wall_ms']<=20000,'invalid init integrity')
   r=q['outcome'];require(u['outcome']==r and r in ('win','loss','draw','invalid'),'outcome');c[sc][r]+=1
   if sc=='standard-development':normal.append((q['map_sha256'],q['setup_sha256'],q['seed'],s))
   if r=='invalid':
    require(isinstance(q['invalid'],dict) and 'terminal_state_sha256' not in q,'masked invalid');timeout.append(dict(scope=sc,seat=s,**{'offender':q['invalid'].get('seat'),'reason':q['invalid'].get('reason'),'tick':q['invalid'].get('tick'),'ms':q['invalid'].get('ms')}))
   else:
    kept=[len([v for v in timing if v['seat']==j]) for j in (0,1)]
    require(q['invalid'] is None and q['native_fallback_frames']==0 and u['verified_original_C'] and u['terminal_sha']==q['terminal_state_sha256'] and q['calls']==kept==[len(tape)]*2 and all(v['wall_ms']<=100 for v in timing),'terminal or resource')
    require(q['scores'][s]==u['score'] and {0:'loss',50:'draw',100:'win'}[u['score']]==r,'result/seat')
    trace=hashlib.sha256()
    for i,(tick,acts) in enumerate(tape):
     require(all(z['tick']==tick and z['seat']==j and z['action']==acts[j] for j,z in enumerate(timing[2*i:2*i+2])),'timing/actions')
     trace.update(json.dumps(acts,sort_keys=True,separators=(',',':')).encode()+b'\n')
    require(trace.hexdigest()==q['trace_sha256'],'actions digest')
    c[sc].update(dict(windows=len(u['short_windows']),requests=u['fire_requests'],shots=u['actual_own_shots'],hits=len(u['hits']),self_hits=len(u['self_hits'])))
   evidence[row['path']]=ev
 require(actual==expected and len(normal)==16 and len(c)==2,'missing planned entries')
 # Locked known dev roster, not a blind set.
 require(roster('Baby-native-development',normal)['registered_original_starts'],'not standard original setup')
 return dict(schema='katatank-2p-portable-evidence-v1',agent_sha256=a_sha,predeclared_sha256=p_sha,executed=18,scopes={k:dict(v) for k,v in c.items()},limits=dict(own_hard_address_space_MiB=512,gvisor=False,official_half_cpu=False,ready_wall_max_ms=max(ready),first_preparation_wall_max_ms=max(prep),first_battle_wall_max_ms=max(battle),all_own_wall_max_ms=max(wall),own_calls=len(wall),own_calls_over_100ms=sum(x>100 for x in wall),max_rss_KiB=max(rss)),invalid=timeout,next=scope_gate(c),artifacts=evidence)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--prereg',required=True);ap.add_argument('--agent',required=True);ap.add_argument('folders',nargs='+');a=ap.parse_args();print(json.dumps(verify(a.prereg,a.agent,a.folders),indent=2))
