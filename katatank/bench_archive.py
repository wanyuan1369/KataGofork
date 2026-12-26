"""Local trusted archive evaluation; no policy learning or network calls."""
import argparse, gzip, hashlib, json, random, tempfile, zipfile
from pathlib import Path

def sha(b): return hashlib.sha256(b).hexdigest()
ARCHIVE_SHA='0e6480792a61afd9307a9c0dc36912699ecdf4d344bebbc405aab9de0053c579'

def inventory(z):
    roster=json.loads(z.read('work/roster.json'))
    paths={}
    for name,meta in roster.items():
        p='work/src/'+('archive/' if '/' in meta['file'] else '')+meta['file']
        data=z.read(p)
        if sha(data)!=meta['sha256']:raise ValueError('opponent hash mismatch: '+name)
        paths[name]=p
    return roster,paths

def split_maps(z,mode,split):
    items=[]
    for p in z.namelist():
        if not (p.startswith(f'work/data/{mode}_') and p.endswith('.gz')):continue
        row=json.loads(gzip.decompress(z.read(p)))
        # Split by archive map ID, not by index or seat. No current-project overlap.
        held=int(sha(('KataTank-v1:'+row['hash']).encode())[:8],16)%5==0
        if held==(split=='holdout'):items.append((p,row['hash']))
    return sorted(items)

def evaluate(R,archive,hero,mode,count,split,seed,only):
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
        roster,paths=inventory(z); temp=Path(temp)
        for i,(name,p) in enumerate(paths.items()):
            q=temp/(str(i)+'.py');q.write_bytes(z.read(p));paths[name]=str(q)
        rng=random.Random(seed);maps=split_maps(z,mode,split);rng.shuffle(maps)
        if count>len(maps):raise ValueError('too many distinct maps')
        choices=sorted(roster) if only is None else only
        if len(set(choices))!=len(choices) or len(choices)<mode-1 or any(n not in roster for n in choices):raise ValueError('invalid roster')
        hero_path=paths[hero] if hero in paths else str(Path(hero).resolve())
        hero_sha=sha(Path(hero_path).read_bytes())
        for k,(path,map_id) in enumerate(maps[:count]):
            row=json.loads(gzip.decompress(z.read(path)))
            # Cover roster cyclically in 2P; sample without replacement in multi-player.
            opponents=[choices[k%len(choices)]] if mode==2 else rng.sample(choices,mode-1)
            for seat in range(mode):
                lineup=[paths[n] for n in opponents];lineup.insert(seat,hero_path)
                match=R.LocalMatch(row['map'],row['spawns'],lineup,['scout']*mode,seed=int(row['seed'][:12],16),strict_timeout=True)
                pts,results=match.run();me=next(r for r in results if r['seat']==seat)
                yield dict(mode=mode,map_id=map_id,split=split,seed=row['seed'],seat=seat,opponents=opponents,opponent_sha256={n:roster[n]['sha256'] for n in opponents},hero_sha256=hero_sha,rank=me['rank'],points=pts[seat],win=pts[seat]==100,timeout=bool(match.timeout_elims[seat]),any_timeout=any(match.timeout_elims),peak_ms=match.max_call_ms[seat],end_tick=match.S.tick)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',required=True);p.add_argument('--hero',required=True);p.add_argument('--mode',type=int,choices=(2,4,6),required=True);p.add_argument('--maps',type=int,default=1);p.add_argument('--split',choices=('train','holdout'),default='holdout');p.add_argument('--seed',type=int,default=123);p.add_argument('--only',nargs='+');p.add_argument('--out',required=True);a=p.parse_args()
    with open(a.archive,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=ARCHIVE_SHA:raise ValueError('archive hash mismatch')
    if a.maps<1:raise ValueError('maps must be positive')
    from katatank.referee_build import load
    R=load()
    with open(a.out,'x',encoding='utf8') as f:
        for row in evaluate(R,a.archive,a.hero,a.mode,a.maps,a.split,a.seed,a.only):
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();print(json.dumps(row,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
