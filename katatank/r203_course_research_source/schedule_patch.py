from pathlib import Path
p=Path(__file__).parent;s=(p.parent/'r203-course-gzip'/'generate.py').read_text()
s=s.replace('itertools,gzip','itertools,gzip,zipfile')
# Exact stage roster not dynamic by score.
s=s.replace("keys=mreg['keys'],transport=", "keys=mreg['keys'],stages=[dict(index=i,keys=[q['key']for q in mreg['keys']if q['index']==i],parts=[[q['key']for q in mreg['keys']if q['index']==i and q['ordinal']%4==j]for j in range(4)])for i in range(6)],transport=")
a=s.index('def run(gen,part):')
s=s[:a]+'''def stage_roster(reg,stage):
 if type(stage)!=int or not 0<=stage<6:raise ValueError('invalid stage')
 keys=[q for q in reg['keys']if q['index']==stage]
 assert len(keys)==8 and len({q['key']for q in keys})==8
 expected=dict(index=stage,keys=[q['key']for q in keys],parts=[[q['key']for q in keys if q['ordinal']%4==j]for j in range(4)])
 assert reg['stages'][stage]==expected and all(len(z)==2 for z in expected['parts'])
 return expected
def stage_gate(reg,stage,part,approval,previous,reg_sha,auth_sha,previous_sha=None):
 roster=stage_roster(reg,stage)
 if type(part)!=int or not 0<=part<4:raise ValueError('invalid worker')
 assert approval['approved'] is True and approval['stage']==stage and approval['registration_sha']==reg_sha and approval['authorization_sha']==auth_sha and approval['roster']==roster
 if stage==0:assert previous is None and previous_sha is None and approval['previous_archive_receipt_sha'] is None
 else:
  assert isinstance(previous,dict) and previous_sha==approval['previous_archive_receipt_sha'] and previous['stage']==stage-1 and previous['registration_sha']==reg_sha and previous['authorization_sha']==auth_sha and previous['roster']==stage_roster(reg,stage-1)
  assert previous['complete'] is True and previous['library_verified'] is True and isinstance(previous['library_id'],str) and previous['library_id'].startswith('libfile_') and previous['zip_sha']==previous['library_download_sha'] and previous['manifest_sha']==approval['previous_manifest_sha']
 return roster['parts'][part]
def verify_zip(p,m):
 with zipfile.ZipFile(p)as z:
  expected={q['path']:q['sha']for q in m['files']};mn='batch-manifest.json'
  assert len(z.namelist())==len(expected)+1 and set(z.namelist())==set(expected)|{mn}
  assert z.testzip() is None and json.loads(z.read(mn))==m
  for n,h in expected.items():assert sha(z.read(n))==h
 return H(p)
def previous_archive(reg,stage,approval):
 ap=P/'archives'/f'stage-{stage}-verified.json';receipt=read(ap);assert H(ap)==approval['previous_archive_receipt_sha']
 mp=P/'archives'/f'stage-{stage}-manifest.json';zp=P/'archives'/f'stage-{stage}.zip';m=read(mp)
 assert H(mp)==receipt['manifest_sha'] and m['complete']is True and m['stage']==stage and m['roster']==stage_roster(reg,stage) and m['registration_sha']==H(P/'registration.json') and m['authorization_sha']==H(P/'authorization-g0.json') and len(m['games'])==8
 assert verify_zip(zp,m)==receipt['zip_sha']==receipt['library_download_sha']
 return receipt,H(ap)
def stage_fixture():
 # Gate tests only, synthetic prior receipts, no actual game/Library claims.
 reg=read(P/'registration.json');rs=H(P/'registration.json');aus='a'*64
 zero=dict(approved=True,stage=0,registration_sha=rs,authorization_sha=aus,roster=stage_roster(reg,0),previous_archive_receipt_sha=None)
 one=dict(approved=True,stage=1,registration_sha=rs,authorization_sha=aus,roster=stage_roster(reg,1),previous_archive_receipt_sha='b'*64,previous_manifest_sha='c'*64)
 prev=dict(stage=0,registration_sha=rs,authorization_sha=aus,roster=stage_roster(reg,0),complete=True,library_verified=True,library_id='libfile_fixture_not_real',zip_sha='d'*64,library_download_sha='d'*64,manifest_sha='c'*64)
 assert len(stage_gate(reg,0,0,zero,None,rs,aus))==2
 assert len(stage_gate(reg,1,3,one,prev,rs,aus,'b'*64))==2
 rejects=[]
 for name,st,pa,ap,pr,ps in [('cross_stage',2,0,one,prev,'b'*64),('wrong_previous_hash',1,0,one,prev,'a'*64),('partial',1,0,one,dict(prev,complete=False),'b'*64),('reuse',1,0,one,dict(prev,stage=1),'b'*64),('unverified_library',1,0,one,dict(prev,library_verified=False),'b'*64),('different_download',1,0,one,dict(prev,library_download_sha='f'*64),'b'*64),('wrong_roster',1,0,dict(one,roster=stage_roster(reg,0)),prev,'b'*64),('wrong_auth',1,0,dict(one,authorization_sha='f'*64),prev,'b'*64),('wrong_manifest',1,0,one,dict(prev,manifest_sha='f'*64),'b'*64),('bad_part',1,4,one,prev,'b'*64),('zero_replay',0,0,zero,prev,'b'*64)]:
  try:stage_gate(reg,st,pa,ap,pr,rs,aus,ps)
  except (AssertionError,ValueError):rejects.append(name)
  else:raise AssertionError(name)
 dump(P/'stage-fixture.json',dict(registration_sha=rs,positive=2,negatives=rejects,scope='synthetic gate fixtures only; no true stage, Library upload or natural game.'))
 print('STAGE-FIXTURE',H(P/'stage-fixture.json'),flush=True)
def run(gen,part,stage):
''' + s[a+len('def run(gen,part):\n'):]
s=s.replace("parent=auth['producer'];cp=W/parent['path'];","""assert not (P/'archives'/f'stage-{stage}-verified.json').exists(),'stage already archived; cannot replay'
 approval=read(P/f'approval-stage-{stage}.json');previous,previous_sha=(None,None)if stage==0 else previous_archive(reg,stage-1,approval)
 allowed=stage_gate(reg,stage,part,approval,previous,H(P/'registration.json'),H(authpath),previous_sha)
 parent=auth['producer'];cp=W/parent['path'];""")
s=s.replace("if key['generation']!=gen or key['ordinal']%4!=part:continue","if key['generation']!=gen or key['key']not in allowed:continue")
s=s.replace("def manifest(gen):",'''def archive_stage(stage):
 reg=read(P/'registration.json');authpath=P/'authorization-g0.json';auth=read(authpath);roster=stage_roster(reg,stage)
 assert reg['source']==source and auth['approved']and auth['registration_sha']==H(P/'registration.json')
 approval=read(P/f'approval-stage-{stage}.json');prev,ps=(None,None)if stage==0 else previous_archive(reg,stage-1,approval)
 stage_gate(reg,stage,0,approval,prev,H(P/'registration.json'),H(authpath),ps)
 out=P/'archives';out.mkdir(exist_ok=True);zp=out/f'stage-{stage}.zip';mp=out/f'stage-{stage}-manifest.json'
 assert not zp.exists()and not mp.exists()
 games=[];files=[]
 for k in roster['keys']:
  folder=P/'g0'/k;r=read(folder/'receipt.json')
  assert r['terminal']and r['game_key']==k and r['registration_sha']==H(P/'registration.json')and r['authorization_sha']==H(authpath)and r['producer']==auth['producer']['identity']
  for rec in r['root_files']:
   p0=folder/rec['npz'];q=folder/rec['json'];assert H(p0)==rec['npz_sha']and H(q)==rec['json_sha']and transport_proof(q)==rec['trace_transport']
  assert len(r['root_files'])==r['roots']and H(folder/'learner.npz')==r['learner_sha']and H(folder/'td.npy')==r['td_sha']and H(folder/r['tape_file'])==r['tape_sha']
  games.append(dict(key=k,receipt_sha=H(folder/'receipt.json'),terminal_tick=r['terminal_tick'],roots=r['roots'],points=r['points']))
  for f in sorted(folder.iterdir()):
   assert f.is_file() and '.tmp'not in f.name
   files.append(dict(path=str(f.relative_to(P)),sha=H(f),bytes=f.stat().st_size))
 assert len(games)==8
 m=dict(complete=True,stage=stage,roster=roster,registration_sha=H(P/'registration.json'),authorization_sha=H(authpath),games=games,files=files)
 dump(mp,m);t=zp.with_suffix('.tmp')
 with zipfile.ZipFile(t,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
  z.write(mp,'batch-manifest.json')
  for f in files:z.write(P/f['path'],f['path'])
 assert verify_zip(t,m)==H(t);os.replace(t,zp)
 print('ARCHIVE',stage,H(mp),H(zp),zp.stat().st_size,flush=True)
def manifest(gen):''')
s=s.replace("elif mode=='run':run(int(sys.argv[2]),int(sys.argv[3]))","elif mode=='run':run(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))\n elif mode=='stage-fixture':stage_fixture()\n elif mode=='archive-stage':archive_stage(int(sys.argv[2]))")
# Explicit verify prior stage and prevent stage archive rewriting; exact stage gate derived from roster.
(p/'generate.py').write_text(s)
