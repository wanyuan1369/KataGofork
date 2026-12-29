"""Fit only intact actual two-seat search traces and natural original-C terminals."""
from katatank.duel_r115_joint import *
from katatank.processed_joint_opponent import paired
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    base=BASE/'r115-joint';out=base/'fit';out.mkdir()
    ds=[];ts=[];checks=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);lib=compile_at(d/'prior');tdlib=build_td(d)
        for i in range(2):
            p=base/str(i);data=read_verified(p,lib);td=targets(tdlib,data,361)
            assert np.array_equal(np.load(p/'td.npy',allow_pickle=False),td);r=paired(data)
            hard=data['target_int16'][r];legal=data['legal'][r]
            assert np.all(hard[~legal]==0)
            from katatank.processed_player_soft import target
            soft=target(torch.from_numpy(hard),torch.from_numpy(legal)).numpy()
            assert np.allclose(soft.sum(1),1,atol=1e-6)
            neg={}
            for name,k,fn in [('swapped_seat','seat',lambda a:a.__setitem__(0,1)),('wrong_tick','tick',lambda a:a.__setitem__(0,-1)),('wrong_tape','joint_replay',lambda a:a.__setitem__((0,0),(a[0,0]+1)%ACTIONS.__len__()))]:
                broken=dict(data);broken[k]=data[k].copy();fn(broken[k])
                try:paired(broken)
                except (ValueError,AssertionError) as e:neg[name]=str(e)
                else:raise AssertionError('negative accepted '+name)
            checks.append(dict(rows=len(td),hard_mass_nonzero=int((hard>0).sum()),soft_mass_nonzero=int((soft>0).sum()),zero_illegal=True,all_pairing=True,negative=neg,td_sha=sha(td.tobytes())))
            ds.append(data);ts.append(td)
    t=TrainerStep(load_checkpoint(CK).model,8,swa_period=48,processed_player_soft=True,processed_joint_opponent=True)
    init=model_fingerprint(t.model);p=t.model.policy_head.conv2p.weight.detach().clone()
    rng=np.random.default_rng(11591);steps=[]
    for k in range(6):
        i=k%2;dd=ds[i];rows=rng.choice(len(ts[i]),8,replace=False)
        entry=t.step(dd,ts[i],rows);entry.update(game=i,rows=rows.tolist())
        grad=t.model.policy_head.conv2p.weight.grad.reshape(t.model.policy_head.num_policy_outputs,ACTION_COUNT,-1)
        entry['head_gradient_norm']=[float(torch.linalg.vector_norm(g)) for g in grad]
        steps.append(entry)
    changes=(t.model.policy_head.conv2p.weight.detach()-p).reshape(t.model.policy_head.num_policy_outputs,ACTION_COUNT,-1)
    ck=out/'updated.ckpt';save_checkpoint(t,ck,'b2c16')
    ct=load_checkpoint(ck,expected_processed_joint_opponent=True,expected_processed_player_soft=True,expected_file_sha256=sha(ck.read_bytes()))
    after=model_fingerprint(ct.model);assert after!=init and after==model_fingerprint(t.model)
    assert ct.state['global_step_samples']==48
    try:load_checkpoint(ck,expected_processed_joint_opponent=False)
    except ValueError:negative_restore=True
    else:raise AssertionError('wrong profile restored')
    (out/'report.json').write_text(json.dumps(dict(source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),checks=checks,steps=steps,before=init,after=after,model_sha=sha(ck.read_bytes()),changed_by_head=[int(torch.count_nonzero(x)) for x in changes],samples=ct.state['global_step_samples'],negative_restore=negative_restore,scope='R115 actual paired opponent hard + both soft original loss methods; offline teacher not real-time competition; no Baby'),indent=2))
if __name__=='__main__':main()
