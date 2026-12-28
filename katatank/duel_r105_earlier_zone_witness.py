"""Earlier fixed departure contrast after all four late grid roots failed.
Reuse exact R104 time filter/controller; no changes to physics or opponent.
Historical old actions only for root reconstruction."""
import argparse
from pathlib import Path
from katatank import duel_r104_timed_zone_witness as base
from katatank.duel_r102_zone_loss import H,read
from katatank.duel_r71_isolated_lineage import dump
EARLY=(1200,1800,2400,3000)
def main(w,out):
 old=w/'r104-zone-time/report.json';r=read(old);assert r['attempts']==4 and r['passed']==0 and all(not x['graph']['found'] for x in r['facts'])
 # New independently fixed earlier times, same R104 routine and all four.
 base.ROOTS=EARLY
 base.main(w,out)
 result=read(out/'report.json');reg=read(out/'registration.json')
 assert reg['root_ticks']==list(EARLY)
 dump(out/'earlier-comparison.json',dict(previous_late_sha=H(old),previous_late_roots=[x['root_tick'] for x in r['facts']],previous_late_success=0,new_registration_sha=H(out/'registration.json'),new_report_sha=H(out/'report.json'),new_roots=list(EARLY),new_passed=result['passed'],scope='Late fixed route screen failed sampled constraints; earlier fixed departure only one neutral own rival continuation. No continuous impossibility theorem, no competitive match/learning.'))
 print('R105_EARLIER',result['passed'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
