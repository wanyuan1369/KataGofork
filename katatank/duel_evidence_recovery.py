"""Nonpromoting recovery records can report missing evidence, not reconstruct it."""
import json,re
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
SCHEMA='katatank-recovery-gap-v1'
PARENT='557eedf5e6eaf56dde18b19591613d39dd211f557a6c21baf3d0a1f1370e64aa'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R72MissingOriginals' and m['parent_receipt_sha256']==parent==PARENT,'wrong recovery basis')
 ff={}
 for n,r in m['artifacts'].items():
  p=inside(root,r['file']);need(H(p.read_bytes())==r['sha256'],'recovery artifact changed: '+n);ff[n]=p
 w=read(ff['witness']);a=read(ff['record']);before=read(ff['before']);after=read(ff['after'])
 need(before==after and before['basis']['receipt_sha256']==PARENT and len(before['nonpromoting_practice_observations'])==21,'not the recovered R71 planner')
 need(w['artifact_kind']=='R72 historical witness recovery receipt, NOT recovered original evidence' and a['kind']=='R72 bounded evidence unavailable at recovery' and a['certified_R72_games']==0 and a['original_bytes_restored'] is False and a['may_promote'] is False,'witness cannot certify missing games')
 need(a['response_original_report_sha256']==w['original_report_sha256'] and a['response_source_commit']==w['last_frozen_source_commit'] and a['r71_library_sha256']=='1f4fa8f275ccc3762a3e2b2011e4951f5026711867fd2988abc042a64b3f4b28' and len(a['missing'])>=2,'incomplete recovery evidence')
 return dict(schema='katatank-confirmed-recovery-gap-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(restored_last_round='R71',restored_receipts=21,recovery_artifact_sha256=H(ff['witness'].read_bytes()),missing_artifact_groups=a['missing'],certified_new_games=0,prior_R72_counts_status='HISTORICAL_WITNESS_ONLY'),scope='Rechecked failure of recovery and verified R71 planner. No new match, missing hashes not revalidated, historical summaries do not enter win or training ledgers.',may_promote=False,open=[dict(id='R72_RAW_EVIDENCE_MISSING',diagnosis='Original post-R71 R72 response-depth and motion/certificate experiments were not uploaded before cloud restoration. All reported results are historical witness only; no certificate, code or strength promotion.',acceptance='Recover exact original source and byte-checked arrays/replays, or publish separate versioned new experiments with new identities and complete raw evidence. Before each subsequent experiment is called finished, upload reproducible artifacts including original inputs, executable source identities and raw outputs. Never reconstruct an old missing record using new numbers.')])
