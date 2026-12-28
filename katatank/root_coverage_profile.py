"""Explicit diagnostic-only upstream root-exploration config projection.
Does NOT implement upstream retrospective playSelection target reduction.
"""
import re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CFG='cpp/configs/training/selfplay1.cfg'
CFG_OID='100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb'
BASELINE='baseline'
EXPERIMENT='upstream-selfplay1-coverage-diagnostic'
def coefficient(profile):
    if profile==BASELINE:return 0.
    if profile!=EXPERIMENT:raise ValueError('unknown root coverage profile')
    p=ROOT/CFG
    oid=subprocess.check_output(['git','-C',str(ROOT),'hash-object',str(p)],text=True).strip()
    if oid!=CFG_OID:raise RuntimeError('upstream selfplay config drift')
    fs=re.findall(r'^rootDesiredPerChildVisitsCoeff\s*=\s*([^#\r\n]+)',p.read_text(),re.M)
    if len(fs)!=1 or float(fs[0])!=2.:raise ValueError('unexpected exact root coverage coefficient')
    return float(fs[0])
def require_training_baseline(profile):
    if profile!=BASELINE:raise ValueError('diagnostic root coverage lacks simultaneous target pruning; raw diagnostic visits are not training targets')
