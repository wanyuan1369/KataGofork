import io,json,struct,tempfile,unittest,zipfile
from pathlib import Path
from katatank.duel_motion_pair_receipt import game
from katatank.duel_r73_findings_receipt import array_bytes,verify_files
class Evidence(unittest.TestCase):
 def fixture(self):
  t=[[i*4,[{},{}]] for i in range(16)];r=[[60,7,7,0,1,0,0.,90.]]
  g=dict(tick=61,seat=0,mode='pure',windows=0,pre_damage_windows=0,requests=0,emissions=0,hits=0,selfhits=0,changed_motion=0)
  return g,dict(tape=t,rows=r,events=[])
 def test_full_offline_no_firing(self):
  g,z=self.fixture();self.assertEqual(game(g,z)['hits'],0)
 def test_added_fire_rejected(self):
  g,z=self.fixture();z['tape'][-1][1][0]['fire']=True
  with self.assertRaises(ValueError):game(g,z)
 def test_motion_does_not_change_fire_actions(self):
  g,z=self.fixture();g['mode']='motion';z['rows'][-1][1]=8;z['rows'][-1][2]=10
  with self.assertRaises(ValueError):game(g,z)
 def test_bad_array_header(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'data.npz';
   with zipfile.ZipFile(p,'w') as z:z.writestr('x.npy',b'not a numpy array')
   with self.assertRaises(ValueError):array_bytes(p,'x',(2,),'<i8')
 def test_external_bytes_hash(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'artifact.json';p.write_text('{}')
   with self.assertRaises(ValueError):verify_files(Path(tmp),{'artifacts':{'data':{'file':p.name,'sha256':'0'*64}}})
