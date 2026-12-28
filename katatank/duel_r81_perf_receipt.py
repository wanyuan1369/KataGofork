"""Recompute measured exact-root cache speed and preserve above-deadline result."""
import collections,json,math,statistics
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_fresh_search_receipt import dist
SCHEMA='katatank-r81-exact-offline-encode-cache-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R81ExactCache' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg=read(f['reg']);p=read(f['partial']);rr=read(f['report']);su=read(f['supp']);sr=read(f['supp_reg']);bd=read(f['boundary']);base=read(f['course']);source=read(f['course_reg'])
 need(h('reg')==rr['registration_sha'] and h('partial')==rr['complete_partial_sha'] and h('supp_reg')==su['registration_sha'] and reg['source']==sr['source']==bd['source'] and not reg['source']['dirty'] and reg['archive_reg']==sr['archive_reg']==h('course_reg') and reg['archive_report']==sr['archive_report']==h('course'),'source binding')
 need(p['roots']==p['total']==rr['roots']==24 and p['facts']==rr['facts'] and reg['repeat']==rr['repeat']==3 and len(reg['roots'])==24,'registered complete clock')
 mapped={(z['map'],z['seat']):z for z in base['rows'] if z['mode']=='guide'};need(len(mapped)==24,'real guide')
 allms={k:[] for k in ('off','on')};faster=hits=misses=0;keys=set()
 for r,q in zip(reg['roots'],p['facts']):
  k=(r['map'],r['seat']);x=mapped[k];need(r==q['root'] and r['row']==0 and r['tick']==60 and k not in keys and x['trace_sha']==r['trace_sha'] and x['labels_sha']==r['labels_sha'] and len(q['timings'])==3 and len(q['result_sha'])==64,'real preregistered pose');keys.add(k)
  by={k:[] for k in allms}
  for pair in q['timings']:
   need(set(pair)=={'on','off'} and pair['on']['current_root_prior_elf_sha']==pair['off']['current_root_prior_elf_sha'] and pair['on']['historical_root_prior_elf_sha']==pair['off']['historical_root_prior_elf_sha'] and pair['off']['cache'] is None,'not matched run')
   for a,t in pair.items():need(math.isfinite(t['elapsed_ms']) and t['elapsed_ms']>0,'elapsed');by[a].append(t['elapsed_ms']);allms[a].append(t['elapsed_ms'])
   hits+=pair['on']['cache']['hits'];misses+=pair['on']['cache']['misses']
  faster+=statistics.median(by['on'])<statistics.median(by['off'])
 need(keys==set(mapped) and len(allms['off'])==len(allms['on'])==72 and hits==rr['cache_hits'] and misses==rr['cache_misses'] and faster==rr['candidate_faster_roots'],'timing counts')
 fact={}
 for a,z in [('off','baseline'),('on','candidate')]:
  v=allms[a];q=rr[z];need(abs(sum(v)-q['sum_ms'])<1e-7 and statistics.median(v)==q['p50'] and max(v)==q['max'] and sum(x>100 for x in v)==q['over100'],'clock aggregate');fact[a]=dict(samples=len(v),total_ms=sum(v),p50=statistics.median(v),peak=max(v),over100=sum(x>100 for x in v))
 need(abs(fact['off']['total_ms']/fact['on']['total_ms']-rr['speedup_sum'])<1e-12,'speed arithmetic')
 # Supplement exact all 22 first legal firing windows, not cherry-picked wins.
 expected={(g['map'],g['seat']):g['windows'][0] for g in mapped.values() if g['windows']}
 roots={(g['map'],g['seat']):g['tick'] for g in sr['roots']};need(roots==expected and len(roots)==22 and len(su['facts'])==23 and bd['r71_root_count']==1,'missing public windows')
 for r,a in zip(sr['roots'],su['facts'][:22]):need(a['root']==r and a['off']['cache'] is None and a['on']['cache']['hits']>0 and len(a['hash'])==64,'supplement matched result')
 extra=su['facts'][-1];need(extra['root']==sr['r71_active'] and extra['root']['own_active']==1 and extra['root']['tick']==1936,'actual previously observed active projectile control')
 return dict(schema='katatank-r81-exact-cache-measured-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(initial_roots=24,repeated_pairs=72,extra_first_windows=22,extra_true_active_projectile_root=1,matched_timing=fact,speedup=rr['speedup_sum'],all_roots_median_faster=faster,cache_hits=hits,cache_misses=misses,source=reg['source'],origin=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival',parameters='R79 original KataGo root/physics and exact input profile')),scope='Equal measured off/on exact public encoding cache only during same frozen offline root; stored output references and benchmark source assert equivalence, historical compiled ELF SHA differs and is retained. No complete new game, no official timing, both profiles exceed 100ms.',may_promote=False,open=[dict(id='OFFLINE_EXACT_CACHE_AND_DATA_THROUGHPUT',diagnosis='Optional root public-encoding cache measured 1.262x on 24x3 roots, extra actual window/own projectile controls. Still all 72 timed candidate calls exceed 100ms; no strength change or deployed approval.',acceptance='Keep default behavior unchanged. Enable only explicit scoped offline data generation; independently verify complete trajectories, actual wall clocks and input/target equivalence for future workloads. Further optimize exact repeated rank/observation, not skip actual validations.')])
