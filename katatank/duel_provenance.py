"""Evidence identity without exposing credentials, filenames outside the checkout or source bytes."""
import hashlib,json,os,subprocess
from pathlib import Path
from katatank.referee_build import ARCHIVE_SHA,SOURCE_SHA
ROOT=Path(__file__).resolve().parent.parent
def identity():
    def git(*a):return subprocess.check_output(['git','-C',str(ROOT),*a])
    # Python and native game-specific files are all tracked. Preserve HEAD, work
    # tree difference and untracked status without emitting user-specific paths.
    d=git('status','--porcelain','--untracked-files=normal')
    if os.environ.get('KATATANK_REQUIRE_CLEAN')=='1' and d:raise RuntimeError('fresh clean checkout required')
    from katatank.duel_safe_fire import profile
    return dict(fire_profile=profile(),commit=git('rev-parse','HEAD').decode().strip(),tree=git('rev-parse','HEAD^{tree}').decode().strip(),dirty=bool(d),tracked_diff_sha256=hashlib.sha256(git('diff','--binary','HEAD','--')).hexdigest(),referee_archive=ARCHIVE_SHA,referee_c=SOURCE_SHA['referee.c'])
def setup_id(row):
    return hashlib.sha256(json.dumps([row['map'],row['spawns'],row['seed'],['scout','scout']],sort_keys=True,separators=(',',':')).encode()).hexdigest()
