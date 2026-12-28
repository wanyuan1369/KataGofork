"""Evidence-only original-game, two-learner projection comparison (stdlib).
No simulation or opponent execution. Original referee safety outputs are bound
but not independently re-executed here; no formal qualification.
"""
import collections,json,math,re
from pathlib import Path
from katatank.duel_course_review import H,read,need,inside
SCHEMA='katatank-projection-match-review-v1'
ARM=('raw','processed')
FILE='99c2c81687f6c31e9419e709ab819dd714e1286a7394c6cd29970ea05cdb2887'
ELF='078d874665466ab721735fda1f62ab277403e77af1987721c0b4041bbc60fe52'
FEATURE='katatank-public-subcell-v2'
def hex64(x):return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x)
def key(r):return (r['map_sha256'],r['setup_sha256'],r['seed'],r['seat'])
def check_tape(row,tape):
 raw=tape.read_bytes();need(H(raw)==row['tape_file_sha256'],'tape SHA')
 t=json.loads(raw);need(isinstance(t,list),'tape type')
 need(all(tick==i*4 and len(a)==2 and all(type(x) is dict for x in a) for i,(tick,a) in enumerate(t)),'tape ticks/actions')
 calls=row['calls'];need(len(calls)==2 and all(type(n) is int and n>=len(t) for n in calls),'call counts')
 if row['outcome']=='invalid':
  need(row['tape_complete'] is False and all(n<=len(t)+1 for n in calls) and row.get('invalid') and row['tick']==len(t)*4,'invalid prefix only')
 else:
  need(row['tape_complete'] is True and calls==[len(t)]*2 and t[-1][0]<row['tick']<=t[-1][0]+4,'complete calls or terminal tick')
  tr=b''.join(json.dumps(a,sort_keys=True,separators=(',',':')).encode()+b'\n' for _,a in t)
  need(H(tr)==row['trace_sha256'] and hex64(row['terminal_state_sha256']),'action trace/terminal identity')
 return sum(bool(a[row['seat']].get('fire')) for _,a in t)
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf)
 need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'scope/basis')
 paths={}
 for k,z in m['artifacts'].items():
  p=inside(root,z['file']);need(H(p.read_bytes())==z['sha256'],'changed artifact '+k);paths[k]=p
 reg=read(paths['registration']);tr=read(paths['training'])
 need(reg['feature']==FEATURE and reg['arms']==list(ARM) and reg['time_limit_ms']==100 and reg['source']['dirty'] is False and reg['scope']=='development; original C full terminal; no official hold-out','registration')
 need(reg['maps_sha']==H(paths['maps'].read_bytes()) and reg['training_report_sha']==H(paths['training'].read_bytes()) and reg['opponent']==dict(file=FILE,lib=ELF),'registered input hashes')
 need(len(reg['keys'])==8 and len({r['map'] for r in reg['keys']})==8 and all(r['seats']==[0,1] and hex64(r['map']) and hex64(r['setup_sha256']) for r in reg['keys']),'registered maps and seats')
 expected={(r['map'],r['setup_sha256'],r['seed'],s) for r in reg['keys'] for s in r['seats']}
 need(not set(reg['training_maps'])&{k[0] for k in expected},'training overlap')
 ex=read(paths['excluded']);wrong=[json.loads(l) for l in paths['excluded-log'].read_text().splitlines()]
 need(ex['status']=='EXCLUDED_WRONG_FEATURE_PROFILE_ALL_ROWS' and len(wrong)==ex['raw_rows']==7 and ex['log_sha']==H(paths['excluded-log'].read_bytes()) and all(r.get('feature_schema')!=FEATURE for r in wrong),'incorrect exclusion provenance')
 injury=read(paths['first-injury']);need(set(injury)==set(ARM),'complete first-injury arms')
 actual={}; summar={}; validkeys={}
 for arm in ARM:
  w=reg['weights'][arm];need(H(paths['weights-'+arm].read_bytes())==w['file_sha']==tr['runs'][arm]['weight_sha'] and w['reported_fingerprint_matches'] is True and w['serialized_tensor_exact'] is True,'registered weight')
  rr=[json.loads(l) for l in paths['eval-'+arm].read_text().splitlines()];rmap={key(r):r for r in rr}
  need(len(rr)==len(rmap)==16 and set(rmap)==expected,'complete key coverage')
  saf=read(paths['safety-'+arm]);ds={(z['map'],z['seat']):z for z in saf['details']}
  need(saf['source_eval_sha256']==H(paths['eval-'+arm].read_bytes()) and len(ds)==len(saf['details'])==16 and set(ds)=={(k[0],k[3]) for k in expected},'safety coverage/hash')
  ir=injury[arm];idmap={(v['map'],v['seat']):v for v in ir['rows']};need(len(ir['rows'])==len(idmap)==16 and set(idmap)==set(ds),'first-injury coverage')
  cnt=collections.Counter();stats={};invalid=[];partial=0;peaks=[]
  for k,r in rmap.items():
   s=ds[k[0],k[3]];i=idmap[k[0],k[3]];need(r['source']==reg['source'] and r['feature_schema']==FEATURE and r['arm']==arm and r['model_sha256']==w['file_sha'] and r['trained_geometry']==reg['training_maps'],'row identity')
   requests=check_tape(r,paths[f'tape-{arm}-{k[0]}-{k[3]}'])
   op=r['opponent'];need(op['file']==FILE and op['library']==ELF and op['native'] is True and op['clock'] is True,'opponent native integrity')
   p=r['peak_ms'];need(len(p)==2 and all(math.isfinite(v) and v>=0 for v in p),'peak timing')
   if r['outcome']=='invalid':
    need(s['valid'] is False and i['valid'] is False and i['invalid']==r['invalid'],'invalid not safety valid');cnt['invalid']+=1;partial+=requests;invalid.append(dict(map=k[0],seat=k[3],tick=r['tick'],peak_ms=p,reason=r['invalid'],deadline_side=('own' if r['invalid'].get('seat')==k[3] else 'opponent') if r['invalid'].get('reason')=='deadline' and r['invalid'].get('seat') in (0,1) else None,partial_requests=requests));continue
   need(r['invalid'] is None and r['outcome'] in ('win','loss','draw') and all(0<v<=100 for v in p) and r['native_fallback_frames']==0 and r['scores'][k[3]]=={'win':100,'loss':0,'draw':50}[r['outcome']],'valid match contract')
   need(s['valid'] is True and s['outcome']==r['outcome'] and s['fire_requests']==requests and s['unknown_projectiles']==0,'safety result/tape requests')
   need(all(z['owner']==k[3] and z['victim']==k[3] for z in s['self_hit_events']) and all(z['owner']==k[3] and z['victim']!=k[3] for z in s['hit_opponent_events']),'damage attribution')
   need(i['valid'] is True and i['terminal_tick']==r['tick'],'first-injury terminal')
   ev=i['events'];enemy=[v for v in ev if v['owner']!=k[3] and v['victim']==k[3]];own=[v for v in ev if v['owner']==k[3] and v['victim']!=k[3]];selfhit=[v for v in ev if v['owner']==v['victim']==k[3]]
   fe=min((v['tick'] for v in enemy),default=None);fo=min((v['tick'] for v in own),default=None)
   need(own==s['hit_opponent_events'] and selfhit==s['self_hit_events'] and [len(enemy),len(own),len(selfhit),fe,fo,fe is not None and (fo is None or fe<fo)]==[i[x] for x in ('enemy_damage','own_damage','self_damage','enemy_first','own_first','first_damage_was_enemy')],'first-injury events/counts')
   stats[k]=dict(enemy_damage=len(enemy),first_enemy=int(i['first_damage_was_enemy']),any_enemy=int(fe is not None),outcome=r['outcome'],requests=requests,emitted=s['own_shots'],hits=len(s['hit_opponent_events']),self_hits=len(s['self_hit_events']),fatal=int(s['fatal_selfshot']),windows=s['contact_certificate_frames']);cnt[r['outcome']]+=1;peaks.append(max(p))
  totals={name:sum(z[name] for z in stats.values()) for name in ('requests','emitted','hits','self_hits','fatal','windows','enemy_damage','first_enemy','any_enemy')}
  need(saf['games']==16 and saf['valid']==len(stats) and saf['WDL']=={k:v for k,v in cnt.items() if k!='invalid'} and [saf[x] for x in ('own_shots','hits_on_opponent','self_hits','selfshot_deaths','eligible_decisions')]==[totals[x] for x in ('emitted','hits','self_hits','fatal','windows')],'safety counters')
  need([ir[x] for x in ('valid','own_damage','enemy_damage','self_damage','first_enemy','any_enemy_damage')]==[len(stats)]+[totals[x] for x in ('hits','enemy_damage','self_hits','first_enemy','any_enemy')],'first-injury totals')
  actual[arm]=stats;validkeys[arm]=set(stats)
  summar[arm]=dict(outcomes=dict(cnt),valid=len(stats),totals=totals,invalid=invalid,partial_requests=partial,max_valid_step_ms=max(peaks,default=None))
 common=validkeys['raw']&validkeys['processed']
 paired={arm:dict(collections.Counter(actual[arm][k]['outcome'] for k in common)) for arm in ARM}
 facts=dict(arms=summar,strict_paired_keys=len(common),strict_paired_WDL=paired,excluded_wrong_profile=len(wrong),new_games=len(expected)*2,formal_qualification=False,first_injury_source_sha256=H(paths['first-injury'].read_bytes()))
 tasks=[]
 if any(z['invalid'] for z in summar.values()):tasks.append(dict(id='PERFORMANCE',diagnosis='Registered processed/raw invalids remain separate from WDL; timing failures include actor seat.',acceptance='Diagnose own vs opponent timing by exact original invalid prefix; reruns cannot replace original failure.'))
 if all(z['totals']['requests']==0 for z in summar.values()):tasks.append(dict(id='NN_ONLY_FIRE',diagnosis='Neither autonomous learner requested fire despite observed certified windows.',acceptance='Train legal conditional requests and seek real emitted shots and enemy hits under unchanged safety and deadline gates.'))
 if any(z['totals']['first_enemy'] for z in summar.values()):tasks.append(dict(id='FIRST_DAMAGE',diagnosis='First enemy injury precedes own hits in independently replayed valid games.',acceptance='Use actual first-injury windows for public motion evaluation, never hidden referee fields at inference.'))
 return dict(schema='katatank-projection-match-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),scope=reg['scope'],facts=facts,open=[dict(id='MATCHED_PROJECTION_EVAL',diagnosis='Compare only common valid keys; independent invalids and recorded native results preserved.',acceptance='Repeat both arms on registered ordinary maps with complete valid traces, no native fallback or deadline misses; do not substitute retries for failures.'),dict(id='NATIVE_WINS',diagnosis='Finite development evidence does not establish all-win or official strength.',acceptance='Actual pure-network wins on multiple fresh maps both seats, zero self damage, no timeout.')]+tasks,may_promote=False)
