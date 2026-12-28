"""Strict review of paired, frozen private development results with saved tapes.
Historical experiments lacking source/tape/setup provenance are ineligible.
"""
import argparse,hashlib,json
from pathlib import Path
from katatank.duel_ledger import sha,check,summarize
from katatank.duel_provenance import setup_id
from katatank.duel_2p_train import load_maps,new_arena
from katatank.checkpoint import load_checkpoint
def verify_file(path,checkpoint,rows,expected_tree):
    cp=load_checkpoint(checkpoint,allow_v17=True);key=sha(checkpoint)
    trained=set(cp.state.get('tank_train_maps',[]))|set(cp.state.get('tank_opponent_train_maps',[]))
    lines=[json.loads(l) for l in Path(path).read_text().splitlines()]
    values=check(lines,key,trained);expanded={}
    for l in lines:
        g=l['map_sha256'];s=l['seat'];row=rows[g];sid=setup_id(row);code=l['source']
        if l['seed']!=row['seed'] or l['setup_sha256']!=sid or code['tree']!=expected_tree or code['dirty'] or l['trained_geometry']!=sorted(trained):raise ValueError('split/source/setup')
        from katatank.referee_build import ARCHIVE_SHA
        if code['referee_archive']!=ARCHIVE_SHA:raise ValueError('referee source')
        if l['outcome']!='invalid':
            p=Path(str(path)+'.tapes')/(g+'-'+str(s)+'.json')
            if sha(p)!=l['tape_file_sha256']:raise ValueError('tape file')
            a=new_arena(row);h=hashlib.sha256()
            for tick,actions in json.loads(p.read_bytes()):
                if a.terminal or a.tick!=tick:raise ValueError('trajectory tick')
                h.update(json.dumps(actions,separators=(',',':'),sort_keys=True).encode()+b'\n')
                a.advance(actions)
            raw,c=a.native_state_bytes();pts,_=a.scores()
            if not a.terminal or a.tick!=l['tick'] or list(l['scores'])!=[pts[0],pts[1]] or h.hexdigest()!=l['trace_sha256'] or hashlib.sha256(raw+bytes(c)).hexdigest()!=l['terminal_state_sha256']:raise ValueError('nonreproducible outcome')
        expanded[g,sid,s]=values[g,s]
    return expanded
def main():
    p=argparse.ArgumentParser()
    for k in ('maps','base-log','candidate-log','base','candidate','expected-tree','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();maps=dict(load_maps(a.maps));x=verify_file(a.base_log,a.base,maps,a.expected_tree);y=verify_file(a.candidate_log,a.candidate,maps,a.expected_tree);result=summarize(x,y)
    result.update(evaluation_tree=a.expected_tree,baseline_sha256=sha(a.base),candidate_sha256=sha(a.candidate),baseline_log_sha256=sha(a.base_log),candidate_log_sha256=sha(a.candidate_log),tape_replayed=True,scope='development only; timing and source provenance are local measurements')
    with open(a.out,'x') as f:json.dump(result,f,indent=2);f.write('\n')
if __name__=='__main__':main()
