"""Supplement archived long-duration development tape for shrinking-window parity.
Current model is NOT the historical actor; action parity is current Torch vs
current standalone only. No new game or training.
"""
import argparse,hashlib,json,runpy
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_provenance import setup_id,identity
from katatank.nn_features import encode_public,ACTIONS
from katatank.trajectory import ModelPrior
from katatank.checkpoint import load_checkpoint
from katatank.duel_safe_fire import point_segment
H=lambda b:hashlib.sha256(b).hexdigest()
def run(w,module,existing,out,report):
    torch.set_num_threads(1);ns=runpy.run_path(str(module));p=ModelPrior(load_checkpoint(w/'r64-generation/continued.ckpt').model)
    src=w/'approach-diverse-native-root-plus-own.jsonl';rows=[json.loads(l) for l in src.read_text().splitlines()]
    r=next(r for r in rows if r['outcome']!='invalid' and r['tick']>=1200);maps=dict(load_maps(w/'private-fixtures/extra-dev-maps.json'))
    geo=r['map_sha256'];seat=r['seat'];setting=maps[geo];assert setup_id(setting)==r['setup_sha256']
    tape=Path(str(src)+'.tapes')/(geo+'-'+str(seat)+'.json');raw=tape.read_bytes();assert H(raw)==r['tape_file_sha256']
    a=new_arena(setting);tr=hashlib.sha256();outrows={};count=0;maxerr=0.
    # Check all retained post-shrink decisions, select earliest in each stratum.
    for tick,acts in json.loads(raw):
        assert a.tick==tick
        if tick>=1200:
            o,c=a.observation(seat);f=encode_public(o,c);g=ns['encode_public'](o,c);assert all(np.array_equal(x,y) for x,y in zip(f,g))
            ref=p([f])[0];new=ns['policy'](o,c);assert np.allclose(ref,new,rtol=1e-5,atol=1e-5) and np.argmax(ref)==np.argmax(new)
            count+=1;maxerr=max(maxerr,float(abs(ref-new).max()));me=o['self']
            near=min((point_segment(me['x'],me['y'],v['x1'],v['y1'],v['x2'],v['y2']) for v in o['map']['walls']),default=1e6)<40
            tags=['shrinking']
            if o['bullets']:tags.append('shrinking-bullets')
            if near:tags.append('shrinking-wall')
            if near and o['bullets']:tags.append('shrinking-bullets-wall')
            if any(b['ownerId']==me['id'] for b in o['bullets']):tags.append('shrinking-own-lock')
            for tag in tags:
                if tag not in outrows:outrows[tag]=dict(o=o,c=c,action=ACTIONS[int(np.argmax(ref))],probabilities=ref.tolist(),legal=f[2].tolist(),map=geo,seat=seat,tick=tick,kind='retained-real-other-weight')
        tr.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n');a.advance(acts)
    st,ch=a.native_state_bytes();assert a.terminal and H(st+bytes(ch))==r['terminal_state_sha256'] and tr.hexdigest()==r['trace_sha256'] and count>0
    merged=json.loads(existing.read_bytes());merged.update(outrows);out.write_text(json.dumps(merged))
    report.write_text(json.dumps(dict(source=identity(),historical_log_sha=H(src.read_bytes()),tape_sha=H(raw),original_model_sha=r['model_sha256'],current_model_sha=H((w/'r64-generation/continued.ckpt').read_bytes()),post_shrink_decisions=count,max_probability_diff=maxerr,selected=list(outrows),scope='older real fixed public inputs, current frozen model parity only, no outcome claim'),indent=2))
    print('SHRINK_PARITY',count,list(outrows),maxerr,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('workspace','module','existing','out','report'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.workspace,a.module,a.existing,a.out,a.report)
