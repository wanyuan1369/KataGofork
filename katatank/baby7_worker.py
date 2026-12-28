"""Isolated stdin/stdout worker for a specific inspected user-supplied opponent.
Launch only using duel_2p_pool (new user/network/PID namespaces).
"""
import base64,hashlib,json,os,runpy,sys,zlib
FILE_SHA='99c2c81687f6c31e9419e709ab819dd714e1286a7394c6cd29970ea05cdb2887'
ELF_SHA='078d874665466ab721735fda1f62ab277403e77af1987721c0b4041bbc60fe52'
def emit(v):print(json.dumps(v,allow_nan=False,separators=(',',':')),flush=True)
if __name__=='__main__':
    if set(os.listdir('/'))-{'tmp','dev','proc','lib64','lib','usr','opponent.py','worker.py'}:raise RuntimeError('mounts')
    if any(x.split(':')[0].strip()!='lo' for x in open('/proc/net/dev').readlines()[2:]):raise RuntimeError('nonlocal network')
    if hashlib.sha256(open('/opponent.py','rb').read()).hexdigest()!=FILE_SHA:raise ValueError('wrong opponent')
    d=runpy.run_path('/opponent.py');core=d['_CORE']
    lib_sha=hashlib.sha256(zlib.decompress(base64.b85decode(d['_SO']))).hexdigest()
    if lib_sha!=ELF_SHA or core is None or not core.clock or d['_SAID']:raise RuntimeError('native core unavailable')
    emit(dict(file=FILE_SHA,library=lib_sha,native=True,clock=True,budget_ms=1000*d['BUDGET']))
    for line in sys.stdin:
        o,c=json.loads(line);answer=d['agent'](o,c)
        # Pinned source inspection: every path to plain requires _CORE=None or _SAID.append.
        if d['_SAID'] or d['_CORE'] is None or not d['_CORE'].clock:raise RuntimeError('native fallback')
        emit(answer)
