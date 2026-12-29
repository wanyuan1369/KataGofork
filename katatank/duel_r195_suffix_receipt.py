"""Fixed synthetic precommitted suffix, not adaptive reproof or attack strength."""
import collections,json,math,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r195-actual-committed-suffix-fixture-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R195ActualCommittedSuffixFixture' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r,a,i,c=(read(f[k]) for k in ('reg','audit','independent','cold'))
 need(i['package_sha']==h('archive') and i['pins']['registration.json']==a['registration_sha']==h('reg') and i['pins']['experiment.py']==a['experiment_sha']==h('experiment') and i['pins']['run.log']==a['original_run_log_sha']==h('original_log') and i['independent_source_sha']==h('independent_src') and i['all_rows_exact'] and r['r194_negative_summary_sha']==h('r194_summary') and not a['may_promote'],'exact fixed experiments and independent original C, no promotion')
 need(r['release_delays']==[0,1,2,3,10] and len(r['fixture_order'])==len(a['results'])==len(i['facts'])==6 and a['original_summary_failure']==i['original_summary_failure'] and 'Missing Path' in a['original_summary_failure'] and a['separate_cold']==i['separate_cold']==c,'keep original failed summary and separate cold setup measurement')
 n=frames=ghost=0;F=[]
 with zipfile.ZipFile(f['archive']) as z:
  p=''
  need(H(z.read(p+'registration.json'))==h('reg') and H(z.read(p+'audit.json'))==h('audit') and H(z.read(p+'run.log'))==h('original_log'),'actual preserved raw run')
  for x,y,b in zip(r['fixture_order'],a['results'],i['facts']):
   name=x['name'];q=json.loads(z.read(p+name+'.json'));need(name==q['name']==b['name'] and len(q['arms'])==len(b['arms'])==2,'all fixed cases, no cherry picking')
   O=[]
   for arm,w in zip(q['arms'],b['arms']):
    proof=arm['proof'];need(arm['arm']==w['arm'] and proof['accepted']==w['accepted'] and proof['reason']==w['reason'] and math.isfinite(arm['ms']) and arm['ms']>=0,'actual isolated proof and real elapsed')
    gh=proof['branches'];need(len(gh)==len(w['ghosts']) and len(arm['actual'])==len(w['actual']),'actual fixture branches and independent source')
    own=enemy=shots=0;gaps=[]
    for g,k in zip(gh,w['ghosts']):
     need(g['delay']==k['delay'] and g['accepted']==k['accepted'] and g['reason']==k['reason'] and len(g['rows'])==k['frames'] and g['self_harm']==k['own_harm'] and g['shots']==k['shots'],'independent original C ghost branch physical/harm')
     ghost+=len(g['rows']);gaps.extend([row['gap'] for row in g['rows']])
    for g,k in zip(arm['actual'],w['actual']):
     need(g['delay']==k['delay'] and g['response']==k['response'] and g['end_tick']==k['end_tick'] and len(g['rows'])==k['frames'] and g['own_projectile_harm']==k['own_harm'] and g['enemy_projectile_harm']==k['enemy_harm'] and g['shots']==k['shots'],'independent full actual response trajectory including damage')
     n+=1;frames+=len(g['rows']);own+=g['own_projectile_harm'];enemy+=g['enemy_projectile_harm'];shots+=g['shots']
    O.append(dict(arm=arm['arm'],accepted=proof['accepted'],reason=proof['reason'],actual_self_harm=own,actual_enemy_harm=enemy,actual_shots=shots,min_gap=min(gaps) if gaps else None,real_candidate_ms=arm['ms']))
   F.append(dict(name=name,arms=O))
 need(n==i['actual_branches']==80 and frames==i['actual_frames']==2072 and ghost==i['ghost_frames']==1896,'real synthetic natural duration not full games')
 old,new=F[0]['arms'];need(F[0]['name']=='sniper_corridor_escape' and not old['accepted'] and old['actual_self_harm']==old['actual_shots']==8 and new['accepted'] and new['actual_shots']==8 and new['actual_self_harm']==new['actual_enemy_harm']==0 and new['min_gap']>413 and all(v['actual_enemy_harm']==0 for x in F for v in x['arms'] if v['accepted']),'actual local suffix avoids proven old self damage but zero certified attack')
 return dict(schema='katatank-r195-actual-committed-suffix-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(fixture_cases=6,actual_branches=n,actual_frames=frames,isolated_frames=ghost,static_actual_selfhits=8,moving_actual_shots=8,moving_actual_selfhits=0,moving_actual_enemyhits=0,per_fixture=F),scope='Only fixed virtual-game synthetic original-C six cases, independent all80 actual and complete isolated traces. Same precommitted legal36-frame no-fire motion suffix across all four possible release worlds then no move/fire, no adaptive replacement implemented. Earlier static locked branch truly self-hits8, new same public domain8 real emissions0 self-hit but also0 enemy hit; near enemy actual hits not certified due possible push. Late terminal cutoff not general, invalid/old-own rejection. Numeric proof only bounded valid source geometry/action commitment. Failed original summary retained, separate cold compile not original. No actual historical new windows, no natural, no deployment, no training.',may_promote=False,open=[dict(id='SELF_HIT',diagnosis='Fixed open-loop motion suffix avoids genuine self-reflected bullets in one synthetic corridor (8/8 real emissions safe vs8 old harm) but no enemy hits; no adaptive public-state replacement or general viability theorem. R194 all near history still rejected by prior moving-lock certificate.',acceptance='Do not expand this zero-hit candidate or alter default safety. Shift to separately registered first-injury evasion learning/real PUCT, with actual source-correct safe windows and emission/hit needed before full natural tests.')])
