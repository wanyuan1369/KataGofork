import pathlib,tempfile,unittest
from katatank.duel_native_multiseed_review import native_stats
class NativeScope(unittest.TestCase):
 def args(self):
  src=dict(dirty=False);r=dict(source=src,roster=[],models={'old-617':{'sha':'own'}},opponent={'file':'file','library':'elf','clock':True,'native':True,'budget_ms':15})
  rows=[];v=dict(games=16,details=[],valid=0,WDL={})
  for n in range(16):
   seat=n%2;g='map'+str(n//2);seed='s'+str(n//2);setup='g'+str(n//2)
   r['roster'].append([g,seat,seed,setup]);rows.append(dict(map_sha256=g,seat=seat,seed=seed,setup_sha256=setup,model_sha256='own',source=src,profile_ablation=False,trained_geometry=[],outcome='invalid',invalid=dict(reason='deadline',seat=seat)))
   v['details'].append(dict(map=g,seat=seat,valid=False))
  return rows,v,r
 def test_missing_denominator(self):
  a,b,c=self.args()
  with self.assertRaisesRegex(ValueError,'denominator'):native_stats(a[:-1],b,c,'old-617',pathlib.Path('.'))
 def test_moved_setup(self):
  a,b,c=self.args();a[1]['setup_sha256']='custom'
  with self.assertRaisesRegex(ValueError,'spawn setup'):native_stats(a,b,c,'old-617',pathlib.Path('.'))
 def test_timeout_record_called_valid(self):
  a,b,c=self.args();b['details'][0]['valid']=True
  with self.assertRaisesRegex(ValueError,'ignored timeout'):native_stats(a,b,c,'old-617',pathlib.Path('.'))
 def test_native_fallback_not_an_ordinary_win(self):
  a,b,c=self.args();a[0].update(outcome='win',invalid=None,native_fallback_frames=1,opponent=c['opponent'],peak_ms=[10,10]);b['details'][0].update(valid=True,outcome='win')
  with self.assertRaisesRegex(ValueError,'downgrade'):native_stats(a,b,c,'old-617',pathlib.Path('.'))
 def test_wrong_actor(self):
  a,b,c=self.args();a[0]['model_sha256']='another'
  with self.assertRaisesRegex(ValueError,'identity'):native_stats(a,b,c,'old-617',pathlib.Path('.'))
