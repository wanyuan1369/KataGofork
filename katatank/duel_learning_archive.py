"""Offline derivative of exact original archived evidence, never plays opponent."""
import argparse,json,hashlib
from pathlib import Path
from katatank.duel_provenance import identity
from katatank.duel_learning_binding import *
def H(x):return hashlib.sha256(x).hexdigest()
def main():
 p=argparse.ArgumentParser()
 for k in ('original','out','mode'):p.add_argument('--'+k,required=True)
 a=p.parse_args();src=Path(a.original);raw=src.read_bytes();code=identity()
 if code['dirty'] or H(raw)!=ARCHIVE_SHA[a.mode]:raise ValueError('exact archive required')
 rows=list(map(json.loads,raw.splitlines()))
 if len(rows)!=16:raise ValueError('incomplete preserved archive')
 dest=Path(a.out);folder=Path(str(dest)+'.tapes');folder.mkdir(exist_ok=False)
 with dest.open('x') as f:
  for x in rows:
   r=archive_row(x,a.mode,code)
   if x['outcome']!='invalid':
    n=x['map_sha256']+'-'+str(x['seat'])+'.json';b=(Path(str(src)+'.tapes')/n).read_bytes()
    if H(b)!=x['tape_file_sha256']:raise ValueError('archived tape SHA')
    (folder/n).write_bytes(b)
   f.write(json.dumps(r,separators=(',',':'))+'\n')
if __name__=='__main__':main()
