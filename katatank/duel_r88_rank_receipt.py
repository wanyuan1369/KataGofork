"""Recompute actual optional exact-beam rank reuse performance evidence."""
import collections,math,statistics
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r88-exact-beam-rank-cache-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R88ExactRankReuse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['reg']);p=read(f['partial']);z=read(f['report']);a=read(f['main_reg']);b=read(f['supp_reg'])
 need(h('reg')==z['registration_sha'] and h('partial')==z['partial_sha'] and p['facts']==z['facts'] and h('main_reg')==r['r81_main_reg'] and h('supp_reg')==r['r81_supp_reg'] and h('main_report')==r['r81_report'] and h('supp_report')==r['r81_supp_report'] and not r['source']['dirty'],'actual previous root source')
 need(p['roots']==p['expected']==len(r['roots'])==46 and r['repeat']==3,'all registered roots')
 key=lambda x:(x['map'],x['seat'],x['tick'],x['row'],x['root_sha'])
 originals={key(x) for x in a['roots']+b['roots']};need(len(originals)==46 and {key(x) for x in r['roots']}==originals,'sample selection unchanged')
 groups=collections.defaultdict(lambda:collections.defaultdict(list));faster=0;requests=emitted=0
 for x,y in zip(r['roots'],p['facts']):
  need(x==y['root'] and len(y['result_sha'])==64 and len(y['timings'])==3,'wrong exact root')
  grp=x['root_group'];s=collections.defaultdict(list)
  for pair in y['timings']:
   need(set(pair)=={'baseline','reuse'} and pair['baseline']['cache']==pair['reuse']['cache'] and pair['baseline']['historical_root_prior_elf_sha']==pair['reuse']['historical_root_prior_elf_sha'] and pair['baseline']['current_root_prior_elf_sha']==pair['reuse']['current_root_prior_elf_sha'],'nonmatched cache or compiled prior')
   for name,v in pair.items():
    need(math.isfinite(v['elapsed_ms']) and v['elapsed_ms']>0,'bad actual time');s[name].append(v['elapsed_ms']);groups[grp][name].append(v['elapsed_ms']);groups['all'][name].append(v['elapsed_ms'])
  faster+=statistics.median(s['reuse'])<statistics.median(s['baseline']);requests+=y['actual_request'];emitted+=y['actual_emitted']
 need(requests==emitted==14 and faster==40 and len(groups['all']['baseline'])==len(groups['all']['reuse'])==138,'actual full input/time')
 result={}
 for grp,acts in groups.items():
  s={}
  for k,ts in acts.items():
   label='baseline' if k=='baseline' else 'candidate';q=z['summary'][grp][label]
   need(abs(sum(ts)-q['sum_ms'])<1e-6 and statistics.median(ts)==q['p50'] and max(ts)==q['max'] and sum(t>100 for t in ts)==q['over100'],'actual timing aggregate')
   s[k]=dict(n=len(ts),sum_ms=sum(ts),median=statistics.median(ts),peak=max(ts),over100=sum(t>100 for t in ts))
  result[grp]=s
 return dict(schema='katatank-r88-exact-offline-rank-speed-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(roots=46,repeated_pairs=138,actual_request_roots=requests,actual_emitted_roots=emitted,faster_median_roots=faster,groups=result,speedup=result['all']['baseline']['sum_ms']/result['all']['reuse']['sum_ms'],origin=dict(baby_role='not_present',baby_action_labels=False,parameters='original exact R79/R81 public physics/beam rank; memoization only')),scope='Matched R81 encode-cache-on baseline against optional rank value reuse on 46 exact original roots. Measured real elapsed and unchanged semantic recorded source, all 138 candidate calls still exceed 100ms. No strength claim.',may_promote=False,open=[dict(id='EXACT_OFFLINE_RANK_THROUGHPUT',diagnosis='Retain optional true same-candidate pure rank reuse after verified 1.166x against prior cache, 6 roots regress; no actual deadline passed.',acceptance='Only explicit offline use with source/target/timing equivalence; next optimize audited public projection/deepcopy overhead if beneficial. Keep deployment gate separate.')])
