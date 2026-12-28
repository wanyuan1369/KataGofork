"""Read public game state only, perform one call in own fresh game process."""
import hashlib,json,resource,runpy,sys,time
def emit(z):print(json.dumps(z,allow_nan=False,separators=(',',':')),flush=True)
start=time.perf_counter();b=open('/agent.py','rb').read()
assert hashlib.sha256(b).hexdigest()==sys.argv[1]
agent=runpy.run_path('/agent.py')['agent']
emit(dict(ready=True,sha=sys.argv[1],import_ms=1000*(time.perf_counter()-start),limit=resource.getrlimit(resource.RLIMIT_AS)[0],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
for ln in sys.stdin:
 o,c=json.loads(ln);a=agent(o,c);emit(a)
