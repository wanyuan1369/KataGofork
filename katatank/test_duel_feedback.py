import hashlib,json,tempfile,unittest
from pathlib import Path
from katatank.baby7_worker import FILE_SHA,ELF_SHA
from katatank.duel_feedback import atomic,claim,finalize
class Feedback(unittest.TestCase):
 def test_fail_closed_and_consume(self):
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);s=d/'queue';p=d/'m.json'
        m=dict(round_id='a',parent=None,expected_games=2,scope='test-only',baseline_sha='a'*64,candidate_sha='b'*64,files={});atomic(p,m)
        z=finalize(s,p);self.assertFalse(z['complete']);self.assertEqual(z['next'],['EVIDENCE'])
        self.assertEqual(finalize(s,p)['revision'],1)
        m.update(round_id='b',parent='a');atomic(p,m)
        with self.assertRaises(ValueError):finalize(s,p)
        c=claim(s,'EVIDENCE');m['claim_id']=c['claim_id'];atomic(p,m);self.assertEqual(finalize(s,p)['revision'],2)
 def test_red_fallback_timeout_zero_fire_all_lost(self):
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);H=lambda b:hashlib.sha256(b).hexdigest();enc=lambda x:json.dumps(x).encode();n=16;g=['%064x'%i for i in range(8)]
        def logs(m,bad=False):
            rs=[]
            for i,k in enumerate(g):
                for seat in (0,1):
                    r=dict(map_sha256=k,setup_sha256=k,seed=i,seat=seat,model_sha256=m,outcome='loss',invalid=None,opponent=dict(file=FILE_SHA,library=ELF_SHA,native=True,clock=True),native_fallback_frames=0,peak_ms=[3,10],terminal_state_sha256='a'*64,scores=[0,100] if seat==0 else [100,0],source={'tree':'c'*40})
                    if bad and i==0 and seat==0:r['native_fallback_frames']=1
                    if bad and i==1 and seat==1:r['peak_ms']=[110,1]
                    rs.append(r)
            return b'\n'.join(map(enc,rs))
        bl=logs('a'*64);ca=logs('b'*64,True);detail=[dict(map=k,seat=seat,valid=True,outcome='loss',own_shots=0,self_hit_events=[],hit_opponent_events=[],fatal_selfshot=False,contact_certificate_frames=0) for k in g for seat in (0,1)]
        entries={'baseline':bl,'candidate':ca,'safety':enc(dict(details=detail,WDL={'loss':16},valid=16,self_hits=0,selfshot_deaths=0,own_shots=0,hits_on_opponent=0)),'training':enc(dict(candidate_sha256='b'*64)),'funnel':enc(dict(model_sha256='b'*64,source_eval_sha256=H(ca),active_decisions=16,attribution={'far':16})),'ci':enc(dict(tree='c'*40,run=1,jobs={'gate':'failure'},live_three_way_pass=False,independent_semantics_executed=False))}
        for key,val in entries.items():(d/key).write_bytes(val)
        m=dict(round_id='x',parent=None,expected_games=16,baseline_sha='a'*64,candidate_sha='b'*64,files={k:{'file':k,'sha256':H(v)} for k,v in entries.items()});p=d/'m';atomic(p,m);r=finalize(d/'queue',p)
        self.assertTrue(r['complete']);self.assertTrue({'PERFORMANCE','NO_FIRE','NO_WINDOW','NATIVE_WINS','UPSTREAM'}<=set(r['next']));self.assertEqual(claim(d/'queue','NO_FIRE')['parent'],'x')
