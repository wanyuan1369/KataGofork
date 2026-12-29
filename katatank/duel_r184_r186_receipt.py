"""Review complete historical own/enemy performance pairs, without rerating games.

Independent review is scoped to complete original-C replay and positive proofs
plus the registered first own subset. Negative rows retain common producer hash.
"""
import collections,math,statistics
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r175_receipt import jl
SCHEMA='katatank-r184-r186-actual-complete-performance-equivalence-v1'

def timings(rows,clock):
 q={}
 for alg in ('old','new'):
  for metric in ('cpu_ms','wall_ms'):
   v=[clock(x)[alg][metric] for x in rows]
   need(v and all(math.isfinite(z) and z>=0 for z in v),'finite actual clock')
   q[alg+'_'+metric+'_sum']=math.fsum(v)
   q[alg+'_'+metric+'_median']=statistics.median(v)
   q[alg+'_'+metric+'_peak']=max(v)
   q[alg+'_'+metric+'_over100']=sum(z>100 for z in v)
 return q

def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R184R186ActualCompletePerformance' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 # Key names are explicit; all subsequent reads use the digest-checked map.
 reg,rr,su,i,fx=(read(f[k]) for k in ('own_reg','own_receipt','own_summary','own_independent','own_fixture_independent'))
 er,ee,es,ei,ep=(read(f[k]) for k in ('enemy_reg','enemy_receipt','enemy_summary','enemy_independent','enemy_positive_receipt'))
 z=read(f['r174_summary']); need(len(z['records'])==len(reg['matches'])==len(er['matches'])==48 and z['natural']==48,'all original natural games, no selection')
 need(rr['registration_sha']==i['registration_sha']==h('own_reg') and i['summary_sha']==h('own_summary') and rr['exact'] and rr['calls']==i['roots']==14704 and rr['source']==reg['source']==i['source'] and not rr['source']['dirty'],'own registration/source and independent scope')
 need(ee['registration_sha']==ei['registration_sha']==es['registration_sha']==h('enemy_reg') and ei['full_receipt_sha']==es['full_receipt_sha']==h('enemy_receipt') and ei['independent_receipt_sha']==es['independent_receipt_sha']==h('enemy_positive_receipt') and ee['calls']==ei['calls']==14704 and ee['differing']==ep['differing']==0 and not er['source']['dirty'],'enemy registration and independent scope')
 need(er['r174_summary_sha']==h('r174_summary') and reg['maps_sha']==er['maps_sha']==h('r174_maps') and er['r174_freeze_sha']==h('r174_freeze') and er['r174_authorization_sha']==h('r174_auth') and reg['bound']['r174-recover-audit/report.json']==h('r174_independent'),'original archive provenance')
 need(reg['optimized_cert_sha']==h('own_cert_src') and reg['auditor_sha']==h('own_runner_src') and er['new_source']==h('enemy_cert_src') and er['r183_summary_sha']==h('r183_summary') and er['r183_independent_sha']==h('r183_independent'),'exact optimization and earlier registered source')
 first=read(f['own_first_receipt']);fs=read(f['own_first_summary']);need(first['calls']==315 and first['roles']=={'own':160,'enemy':155} and first['registration_sha']==h('own_reg') and first['source']==reg['source'] and first['exact'] and su['first_summary_sha']==h('own_first_summary') and fx['fixtures_sha']==h('own_fixtures') and fx['boundary_sha']==h('own_boundary') and fx['hidden_twins']==23 and fx['boundary']==8 and len(read(f['own_fixtures']))==23 and len(read(f['own_boundary'])['cases'])==8,'registered first subset, hidden-twin and boundary audit')
 ow=[];en=[];positive=[];firstown=[];firstall=0;seen=set();actual_old_invalid=collections.Counter();first_keys=set()
 F={x['key']:x for x in i['facts']};G={x['key']:x for x in ei['facts']}
 for x,om,em in zip(z['records'],reg['matches'],er['matches']):
  key=(x['index'],x['seat'],x['arm']);k='%s-%s-%s'%key;s=key[1];e=1-s
  need(k not in seen and list(key)==om['key']==em['key'],'same original registered key');seen.add(k)
  def p(n):return f[k+'_'+n]
  def sha(n):return H(p(n).read_bytes())
  q=read(p('orig_funnel'));t=read(p('orig_tape'));a=jl(p('own_rows'));b=jl(p('enemy_rows'));ar=read(p('own_matchreceipt'));br=read(p('enemy_matchreceipt'));ind=read(p('enemy_positive'))
  need(sha('orig_funnel')==x['funnel_sha']==om['funnel_sha']==em['funnel_sha'] and sha('orig_tape')==x['tape_sha']==om['tape_sha']==em['tape_sha'] and sha('orig_result')==x['result_sha']==om['result_sha']==em['result_sha'] and len(q)==len(t)==len(a)==len(b)==x['roots']==ar['calls']==br['calls'],'all actual original rows and both callbacks')
  need(sha('own_rows')==ar['calls_sha']==F[k]['full_sha'] and sha('enemy_rows')==br['rows_sha']==G[k]['rows_sha']==ind['record_sha'] and sha('enemy_positive')==G[k]['independent_sha'] and ar['terminal_sha']==br['terminal_sha']==F[k]['terminal']==G[k]['terminal']==x['terminal_sha'],'independently replayed terminal and exact raw files')
  facts={v['row']:v for v in ind['facts']};pcount=0
  for j,(u,v,y,w) in enumerate(zip(q,t,a,b)):
   need(y['key']==w['key']==list(key) and y['row']==w['row']==j and y['tick']==w['tick']==u['tick'] and y['native_sha']==w['native_sha']==u['before_sha'] and y['public_sha']==u['public_sha_by_seat'][s] and w['public_sha']==u['public_sha_by_seat'][e] and y['role']=='own' and w['seat']==e and w['role']=='actual_enemy','original actual subject identity/state, not hypothetical other seat')
   need(y['action']==u['action'] and y['fire_legal']==u['legal_fire'] and y['original_ms']==u['ms'][s] and len(y['short'])==97 and all(type(c) is bool for c in y['short']) and len(y['hashes'])==7 and len(y['times'])==1 and sorted(y['times'][0]['order'])==[0,1],'own source retained full 97 booleans + five features, logits and value common digest')
   need(w['same'] and w['archive_equal'] and w['old_sha']==w['new_sha'] and w['old_mask']==w['new_mask']==u['opponent_legacy_mask'] and w['old_raw']==w['new_raw'] and w['old_reason']==w['new_reason'] and w['old_used_raw']==w['new_used_raw']==u['enemy_used_raw'] and sorted(w['order'])==['new','old'],'enemy original raw response equality')
   if y['fire_legal']:positive.append(dict(key=k,row=j,public_sha=y['public_sha'],fire=y['fire_legal']))
   if w['positive']:
    pcount+=1;witness=facts[j]
    need(w['old_proof']==w['new_proof'] and witness['same'] and witness['positive'] and witness['public_sha']==w['public_sha'] and witness['old_sha']==witness['new_sha']==w['old_sha'] and witness['tick']==w['tick'] and witness['seat']==e,'complete independent positive raw proof')
   else:need(j not in facts,'unexpected negative counted independently recomputed')
   ow.append(y);en.append(w);actual_old_invalid['own']+=u['ms'][s]>100;actual_old_invalid['enemy']+=u['ms'][e]>100
  need(pcount==len(facts)==G[k]['positive']==br['counts']['positive'],'all enemy true positives independently checked')
  if k+'_first_rows' in f:
   aa=jl(p('first_rows'));r0=read(p('first_receipt'))
   need(sha('first_rows')==r0['calls_sha']==F[k]['first_sha'],'independent registered first raw file')
   for y in aa:
    j=y['row'];role=y['role'];subject=s if role=='own' else e;firstkey=(key,j,subject)
    need(firstkey not in first_keys and y['public_sha']==q[j]['public_sha_by_seat'][subject] and y['tick']==q[j]['tick'],'first subset exact original subject')
    first_keys.add(firstkey);firstall+=1
    if role=='own':
     need(y['short']==a[j]['short'] and y['hashes']==a[j]['hashes'] and y['action']==a[j]['action'] and y['fire_legal']==a[j]['fire_legal'] and len(y['times'])==3 and len(y['other_models'])==2,'first160 own compared three weights and repeat timing')
     firstown.extend(y['times'])
 need(len(ow)==len(en)==14704 and len(positive)==su['own_with_fire']==36 and positive==i['positive'] and ei['positive']==es['independent_positive']==263 and sum(x['positive'] for x in en)==263 and sum(x['old_used_raw'] for x in en)==165 and actual_old_invalid=={'own':98,'enemy':86},'full denominator and unchanged original deadlines')
 expected={(tuple(v['key']),v['row'],v['seat']) for v in reg['targets']}
 need(len(expected)==firstall==len(first_keys)==315 and expected==first_keys and len(firstown)==480,'no missing historical slow/control subjects')
 A=timings(ow,lambda x:x['times'][0]);B=timings(en,lambda x:x['clock']);C=timings([x for x in en if x['old_used_raw']],lambda x:x['clock']);D=timings(firstown,lambda x:x)
 need(A['old_wall_ms_over100']==i['timing']['old_wall_over100']==123 and A['new_wall_ms_over100']==i['timing']['new_wall_over100']==34 and B['old_wall_ms_over100']==ei['timing']['old']['wall_gt100']==47 and B['new_wall_ms_over100']==ei['timing']['new']['wall_gt100']==23 and D['old_wall_ms_over100']==fs['stats']['all']['old_wall_over100']==35 and D['new_wall_ms_over100']==fs['stats']['all']['new_wall_over100']==20 and B['new_wall_ms_peak']>B['old_wall_ms_peak'],'actual new timing including worsened tail; no old rerating')
 return dict(schema='katatank-r184-r186-actual-complete-performance-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(original_matches=48,original_own_deadlines=98,original_enemy_deadlines=86,historical_own_callbacks=14704,historical_enemy_callbacks=14704,own_short_bools=14704*97,first_calls=315,first_own_repeated_pairs=480,own_independent_positive=36,enemy_independent_positive=263,enemy_raw_used=165,own_timing=A,enemy_timing=B,enemy_raw_timing=C,first_own_timing=D,hidden_twins=23,boundary=8),scope='Actual original-C replay of all historical 48/14704 roots each callback. Producer compares old/new full outputs. Independent own first160 all three weights and all36 positive legal-fire rows independently re-forwarded (dedup overlap), and all263 positive enemy raw proofs independently reconstructed; negative unsampled rows store common producer digest, not independent double forward. Original184 timeouts and outcomes unchanged. New warm single-factor runtime timings include remaining delays and worse enemy peak. Not a merged/default actor, no new match, no full0.5CPU deployment qualification.',may_promote=False,open=[dict(id='FIRST_COMBAT_DEADLINE',diagnosis='Own exact historical candidate123 to34 and enemy47 to23 new warm wall calls >100; enemy peak rises315.609 to413.033; original184 untouched. Need actual end-to-end combined interaction, cold and latency tail.',acceptance='R187 fixed315 mixed own/opponent four-arm combination with all original proofs/features/masks/logits/value/actions and boundaries/hidden twins equal, explicit separate artifact, independent recheck; only then fixed full new natural standard Baby evaluation exact identity and all original timing validity. No retroactive adjudication or guarantee.')])
