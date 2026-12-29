"""Public hint independence and real guide support audit over all stored tapes."""
from katatank.duel_r118_joint import *
from katatank.nn_features import encode_public
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    folder=BASE/'r118-joint';results=[]
    for i in range(4):
        p=folder/str(i);reg=plans()[i];a=arena(reg)
        tr=json.loads((p/'trace.json').read_text())
        report=json.loads((p/'report.json').read_text())
        z=np.load(p/'learner-view.npz',allow_pickle=False);legal=z['legal'];hints=[]
        for j,rt in enumerate(tr['root_trace']):
            b=a.clone()
            for k,t in enumerate(b.match.S.tanks[:2]):
                t.cooldown+=7;t.inFlight+=1;t.kills+=2;t.elimTick+=9;t.ammoAtElim+=1
            for bullet in b.match.S.bullets:
                if bullet.active:bullet.bounces+=1
            for k in range(2):
                r=2*j+k;o,c=a.observation(k);o2,c2=b.observation(k)
                assert (o,c)==(o2,c2)
                mask=encode_public(o,c)[2];mask2=encode_public(o2,c2)[2]
                assert np.array_equal(mask,mask2) and np.array_equal(mask,legal[r])
                h=public_hint(o,mask);assert h==public_hint(o2,mask2)==rt['seats'][k]['guide']['action']
                hints.append(h)
            a.advance([dict(ACTIONS[k]) for k in z['joint_replay'][j]])
        assert a.terminal and native_sha(a)==report['terminal_sha']
        v=z['search_visits'];t=z['target_int16'];ch=z['chosen'];rows=[r for r,h in enumerate(hints) if h is not None]
        offvis=sum(np.delete(v[r],hints[r]).sum()>0 for r in rows)
        offtar=sum(np.delete(t[r],hints[r]).sum()>0 for r in rows)
        alt=sum(ch[r]!=hints[r] for r in rows)
        fire_access=legal[:,FIRE].any(1);fire_rows=np.flatnonzero(fire_access)
        results.append(dict(game=i,source=tr['source'],public_twins=len(hints),battle_hints=len(rows),offhint_visit_rows=int(offvis),offhint_target_rows=int(offtar),offhint_selected_rows=int(alt),processed_fire_rows=int(t[:,FIRE].any(1).sum()),processed_diff_raw_rows=int((np.abs(t/t.sum(1,keepdims=True)-v/v.sum(1,keepdims=True)).max(1)>1e-7).sum()),joint_visits=int(z['root_joint_counts'].sum()),terminal_sha=report['terminal_sha'],checked_hashes=report['sha256']))
    (folder/'public-audit.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
