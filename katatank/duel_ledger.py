"""Build a fact-only paired development verdict for the next session (no auto-promotion)."""
import argparse,collections,hashlib,json,math,re
from pathlib import Path
from katatank.baby7_worker import FILE_SHA,ELF_SHA

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(rows,model,training=()):
    expected={'file':FILE_SHA,'library':ELF_SHA,'native':True,'clock':True,'budget_ms':15.}
    d={}
    for r in rows:
        g=r['map_sha256'];s=r['seat'];v=r['outcome']
        if r['model_sha256']!=model or not re.fullmatch('[0-9a-f]{64}',g) or g in training or s not in (0,1) or (g,s) in d:raise ValueError('model/split/duplicate')
        if v=='invalid':
            if not r.get('invalid'):raise ValueError('invalid without reason')
        else:
            p=r['scores']
            if (r.get('invalid') is not None or r['opponent']!=expected or r['native_fallback_frames']!=0 or
                r['tick']<=0 or len(r['calls'])!=2 or r['calls']!=[math.ceil(r['tick']/4)]*2 or
                len(r['peak_ms'])!=2 or not all(0<x<=100 for x in r['peak_ms']) or
                not re.fullmatch('[0-9a-f]{64}',r['trace_sha256']) or len(p)!=2 or sum(p)!=100 or
                any(x not in (0,50,100) for x in p) or v!={0:'loss',50:'draw',100:'win'}[p[s]]):
                raise ValueError('unproven result')
        d[g,s]=v
    if not d or any((g,1-s) not in d for g,s in d):raise ValueError('missing reverse seat')
    return d
def summarize(base,candidate):
    if set(base)!=set(candidate):raise ValueError('unmatched keys')
    def counts(d):return {v:list(d.values()).count(v) for v in ('win','draw','loss','invalid')}
    pair=collections.Counter(base[k]+'->'+candidate[k] for k in base)
    state='not_promoted'
    if 'invalid' in base.values() or 'invalid' in candidate.values():action='Fix or separately retry invalid keys; preserve invalid records.'
    elif all(v=='win' for v in candidate.values()):action='Freeze a candidate, then evaluate separately on withheld independent maps; no universal guarantee.'
    else:action='Diagnose terminal trajectories on training maps and improve the search budget/data coverage. Do not spend a 5000-match gate on a failing candidate.'
    return dict(experiment='development_not_acceptance',baseline=counts(base),candidate=counts(candidate),paired_transitions=dict(sorted(pair.items())),decision=state,next_action=action)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('baseline','candidate','base-checkpoint','candidate-checkpoint','train-report','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();report=json.loads(Path(a.train_report).read_text());train={z['map_sha256'] for z in report['matches']}
    base,model=sha(a.base_checkpoint),sha(a.candidate_checkpoint)
    if base!=report['base_sha256'] or model!=report['checkpoint_sha256'] or base==model:raise ValueError('checkpoint ancestry')
    def read(path,m):return check([json.loads(s) for s in Path(path).read_text().splitlines()],m,train)
    result=summarize(read(a.baseline,base),read(a.candidate,model));result.update(base_sha256=base,candidate_sha256=model,baseline_log_sha256=sha(a.baseline),candidate_log_sha256=sha(a.candidate),training_report_sha256=sha(a.train_report))
    with open(a.out,'x') as f:json.dump(result,f,indent=2);f.write('\n')
if __name__=='__main__':main()
