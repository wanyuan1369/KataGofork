"""Strict failed-and-recovered deterministic terminal leaf caching, not new game strength."""
import ast,collections,copy,json,math,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r182-exact-locked-terminal-cache-review-v1'
CLOCK_ROW=('search_ms','response_ms','total_teacher_ms')
CLOCK_REC=('teacher_over100','response_over100','teacher_peak','response_peak')
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def npydigest(b):
 need(b[:8]==b'\x93NUMPY\x01\x00','actual typed npy');n=struct.unpack('<H',b[8:10])[0];v=ast.literal_eval(b[10:10+n].decode().strip());need(v['fortran_order'] is False and 'O' not in v['descr'],'typed payload not object')
 return H(canon([v['descr'],v['shape']])+b[10+n:])
def typed(p):
 if p.suffix=='.npy':return npydigest(p.read_bytes())
 with zipfile.ZipFile(p) as z:
  return {k[:-4]:npydigest(z.read(k)) for k in sorted(z.namelist())}
def non_time(x):
 x=copy.deepcopy(x)
 for k in CLOCK_ROW:x.pop(k)
 if 'check' in x['intervention']:x['intervention']['check'].pop('precheck_ms')
 return x
def describe(d,sha):
 rc=read(d/'receipt.json');rows=[];files={}
 need(not (d/'first_action_mismatch.json').exists() and rc['first_action_matches'],'true original first action')
 for j in range(rc['roots']):
  a=d/f'{j}.json';p=d/f'{j}.npz';x=read(a);need(x['root_prior']['library_sha256']==sha and H(p.read_bytes())==x['row_sha'],'actual root library identity and row bytes');files[a.name]=H(a.read_bytes());files[p.name]=H(p.read_bytes());rows.append(dict(non_time=non_time(x),typed=typed(p)))
 for k in ('receipt.json','actual_pvt.npz','actual_td.npy'):files[k]=H((d/k).read_bytes())
 need(files['actual_pvt.npz']==rc['pvt_sha'] and files['actual_td.npy']==rc['td_sha'],'actual PVT TD bytes')
 return dict(rows=rows,receipt={k:v for k,v in rc.items() if k not in CLOCK_REC},pvt=typed(d/'actual_pvt.npz'),td=typed(d/'actual_td.npy')),files,{k:rc[k] for k in CLOCK_REC}
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R182StrictLockedTerminalCache' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 fail=read(f['failure']);fr=read(f['failed_reg']);build=read(f['build']);r=read(f['registration']);z=read(f['summary']);a=read(f['independent']);old=read(f['r178_registration']);osum=read(f['r178_summary'])
 need(r['source']==z['source']==a['source'] and not r['source']['dirty'] and r['old_registration']==fr['old_registration']==h('r178_registration') and r['catalog_sha']==fr['catalog_sha']==h('r178_catalog') and r['old_audit']==fr['old_audit']==a['old_audit']==[h('r178_independent'),h('r178_macro')] and r['source_scope']['build_report_sha']==a['build_report_sha']==h('build') and z['registration_sha']==a['registration_sha']==h('registration') and a['summary_sha']==h('summary'),'actual exact original independent source and recovered locked cache registration')
 need(fail['status']=='strict_non_time_library_sha_drift_failure' and fail['cache_hits']==fail['credited_macro']==0 and fail['new_natural']==2 and fail['not_started']==[14,15] and a['failed_roots']==20,'initial strict failure preserved with no false credit')
 bs=build['builds'];oldsha=bs['old-a'];newsha=bs['new-a'];need(oldsha==bs['old-b']==r['source_scope']['locked_library_sha']==z['locked_sha']==h('old_a')==h('old_b')==h('locked') and newsha==bs['new-b']==h('new_a')==h('new_b') and oldsha!=newsha,'actual two exact old and two exact new rebuilt binary bytes, pinned real old file')
 oldb=f['old_a'].read_bytes();newb=f['new_a'].read_bytes();offsets=[j for j,(a0,b0) in enumerate(zip(oldb,newb)) if a0!=b0];need(len(oldb)==len(newb)==43544 and offsets==build['all_different_offsets']==a['elf_different_offsets'] and len(offsets)==22 and set(build['different_sections'])=={'.rodata','.note.gnu.build-id'} and build['bytes_equal_after_exact_path_and_note_replacement'],'actual 22 differing original compiled bytes, not SHA waiver')
 for x in fail['facts']:
  i=x['root'];folder=f['failed_reg'].parent/f'root-{i}'/'00';d0=f['r178_registration'].parent/f'root-{i}'/'terminal'/'00';v0,_,_=describe(d0,oldsha);v1,_,_=describe(folder,newsha);need(v0['receipt']==v1['receipt'] and v0['pvt']==v1['pvt'] and v0['td']==v1['td'] and len(v0['rows'])==len(v1['rows'])==len(x['root_non_time_differences']) and x['actual_natural_new']==1 and x['cache_hits']==x['credited_macro']==0,'actual failed new complete natural data still matched other evidence')
  for u,v,w in zip(v0['rows'],v1['rows'],x['root_non_time_differences']):
   need(w=={'root_prior.library_sha256':[oldsha,newsha]} and u['typed']==v['typed'],'only actual recorded library SHA differed');v['non_time']['root_prior']['library_sha256']=oldsha;need(u==v,'other non-time source data exact; diagnostic only, not an acceptance relaxation')
 need(len(r['keys'])==len(r['groups'])==10 and len(r['rootvisits'])==64 and len(r['negative_key_fields'])==20 and set(r['negative_key_fields'])==set(next(iter(r['keys'].values()))) and r['clock_exclusions']==dict(row=list(CLOCK_ROW)+['intervention.check.precheck_ms'],receipt=list(CLOCK_REC),visit=['elapsed_ms']),'complete registered cache identity fields and explicit clock-only exclusions')
 for key,k in r['keys'].items():need(H(canon(k))==key and k['source']==r['source_scope'] and k['model_sha']==h('model'),'exact complete frozen key, canonical source/model bytes')
 oldrows={}
 for key,v in r['groups'].items():
  need(key in r['keys'] and len({x['signature'] for x in v})==1,'registered historical deterministic group')
  for x in v:
   i=x['root'];j=x['visit'];d=f['r178_registration'].parent/f'root-{i}'/'terminal'/f'{j:02d}';v0,files,clock=describe(d,oldsha)
   need(H(canon(v0))==x['signature'] and files==x['files'] and clock==x['clocks'] and x['key']==key and (i,j) not in oldrows,'actual all64 historical deterministic signatures and original clock kept')
   oldrows[i,j]=x
 need(len(oldrows)==64 and oldrows=={(x['root'],x['visit']):x for x in r['rootvisits']},'no repeated registration accounting')
 I={(x['root'],x['visit']):x for x in a['facts']};need(len(I)==len(a['facts'])==64,'all independent cache and actual macro validation');C=collections.Counter();T=collections.Counter()
 for e in z['roots']:
  i=e['root'];d=f['registration'].parent/f'root-{i}';before=f['r178_registration'].parent/f'root-{i}'/'terminal';p=read(d/'report.json');q=read(d/'root-summary.json');oldq=read(before/'root-summary.json')
  need(p['source']==r['source'] and p['macro_exact'] and p['visits']==16 and p['unique']==e['unique'] and p['hits']==e['hits'] and p['unique']+p['hits']==16 and H((d/'report.json').read_bytes())==e['report_sha'] and H((d/'root-summary.json').read_bytes())==e['summary_sha'] and H((before/'root-summary.json').read_bytes())==e['old_summary_sha'] and e['identical'] and all(q[k]==oldq[k] for k in q if k not in ('visits','source','registration_sha')) and q['prior_trace']['library_sha256']==oldsha,'exact original root PUCT/LCB/Q/behavior/sample/locked library, not approximate')
  unique={}
  for j,v in enumerate(q['visits']):
   f0=d/f'{j:02d}';orig=oldq['visits'][j];y=I[i,j];o=oldrows[i,j];key=o['key']
   need(v==read(f0/'visit.json') and all(v[k]==orig[k] for k in orig if k not in ('receipt_sha','elapsed_ms')) and v['cache_key']==y['key']==key and v['credited'] and v['source_visit']==y['source_visit'] and v['cache_hit']==y['hit'] and v['original_clock']==y['original_clock']==o['clocks'],'actual new original-C first edge and backed real previous terminal value with original time kept')
   src=d/v['source_visit'];desc,files,clock=describe(src,oldsha);need(v['source_files']==files and v['receipt_sha']==files['receipt.json']==y['receipt_sha'] and v['source_clock']==clock==y['clock'] and v['terminal_sha']==desc['receipt']['terminal_sha']==y['terminal'] and H(canon(desc))==r['groups'][key][0]['signature'],'actual new truly replayed all-row exact source tape and immutable hit key')
   if v['cache_hit']:need(unique[key]==v['source_visit'] and int(v['source_visit'])<j and not (f0/'receipt.json').exists(),'hit points to earlier same-key newly completed real tape, not a new game')
   else:
    need(key not in unique and src==f0,'first source actually complete new natural tape');unique[key]=v['source_visit'];T.update(new_unique=1,rows=len(desc['rows']),teacher_over100=clock['teacher_over100'],response_over100=clock['response_over100'])
   C[i]+=v['cache_hit'];T.update(cache_hits=v['cache_hit'],actual_macro_edges=1)
  need(len(unique)==p['unique'] and C[i]==p['hits'],'actual per-root unique/hit accounting')
 need(dict(T)==dict(new_unique=10,rows=107,teacher_over100=91,response_over100=0,cache_hits=54,actual_macro_edges=64) and a['new_unique']==z['actual_new_natural']==10 and a['new_rows']==z['actual_new_unique_root_rows']==107 and a['hits']==z['cache_hit']==54 and a['old_group_count']==10 and z['old_natural_root_rows']==769 and z['actual_new_macro_edges']==64 and a['teacher_over100']==91 and a['response_over100']==0,'actual complete independent new unique and cache replay counts')
 return dict(schema='katatank-r182-exact-locked-terminal-cache-evidence-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(initial_strict_failed=True,failed_actual_natural=2,failed_non_time_rows=20,failed_cache_credit=0,exact_old_library_sha=oldsha,new_path_library_sha=newsha,elf_diff_bytes=22,actual_new_unique_natural=10,actual_new_inner_rows=107,actual_macro_first_edges=64,actual_hits=54,old_actual_original_rows=769,new_teacher_over100=91,old_teacher_over100=747,all_original_root_math_exact=True,actual_cpu_wall=z['new_cpu_wall_s']),scope='R182 first actual strict compiler-library-SHA failure, two complete natural trajectories, no credit. R182b actual original-path full library SHA recreated twice, different new-path ELF bytes in path/build-ID only; exact old bytes locked without relaxing checks. R182c all64 old same-key signatures independently rederived, 10 new actual full natural trajectories/107 inner roots, all54 hits point to those new tapes and revalidate whole original C path; all64 actual macro first edges/original PUCT/LCB/behavior exact. Same fixed old source/seed/model/maps only, no proof arbitrary external strategy/hardware. New clocks actual and not old times; most teacher steps exceed strict deadline, zero new competitive claim.',may_promote=False,open=[dict(id='RECOVERABLE_BATCH_EVIDENCE',diagnosis='Strict full key/byte acceptance rejected library SHA drift despite numerical equivalence. Exact original-path recompile restored old full SHA; R182c 10 actual new unique natural trajectories and54 same-key cached references reproduce all64 original macro edges/backup/labels exactly. No new independent states/strength.',acceptance='Use this exact cache only in subsequently registered same full native/changes/seat/map/variant/seed/actual model/source/library/rules/raw response contexts; first actual complete natural source per unique key, replay/verify before credit, no cross-root reuse. Preserve duplicate/cache/macro visits separately from true unique natural data. If any divergence or time-dependent behavior reject rather than modify checks. New prospective multi-map development course labels only after complete true response/termination, not a competitive clock claim.')])
