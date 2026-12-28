"""Recompute unchanged original nonspatial bytes and actual spatial direction
census from the complete 580-row public egocentric conversion."""
import itertools,json,math,statistics,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r84_row_receipt import payload
from katatank.course80_row_commitment import FIELDS,TD
SCHEMA='katatank-r85-exact-egocentric-geometry-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R85EgocentricGeometry' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg=read(f['reg']);r=read(f['report']);iv=read(f['ind']);rows=read(f['rows']);orig=read(f['source_reg']);idx=read(f['source_index']);need(reg['source']==r['source']==iv['source'] and r['source']['dirty'] is False and h('reg')==r['registration_sha']==iv['registration_sha'] and h('report')==iv['conversion_report_sha'] and h('source_reg')==reg['archive_reg'] and h('source_index')==reg['archive_index'],'actual source')
 exact={(x['map'],x['seat']):x for x in idx['facts'] if x['mode']=='guide'};need(len(exact)==len(reg['entries'])==len(r['facts'])==len(iv['records'])==24,'full guides')
 n=0;changed=0
 for e,g,a in zip(reg['entries'],r['facts'],iv['records']):
  key=(e['map'],e['seat']);x=exact[key];p=f['source_reg'].parent/f"full-{e['index']}-{e['seat']}-guide"/'actual-search.npz';q=f['reg'].parent/g['file'];N=e['rows']
  need(e['labels_sha']==x['labels_sha']==H(p.read_bytes()) and e['trace_sha']==x['trace_sha'] and H(q.read_bytes())==g['converted_sha']==a['converted_sha'] and a['map']==e['map'] and a['seat']==e['seat'] and g['global_exact'] and g['legal_exact'] and g['actual_labels_exact'] and g['td_exact'] and a['terminal_sha']==g['terminal_sha'],'exact same source')
  with zipfile.ZipFile(p) as old,zipfile.ZipFile(q) as new:
   fields={**FIELDS,'td':TD}
   for k,(dt,shape) in fields.items():
    aa,w=payload(old,k,N,dt,shape);bb,_=payload(new,k,N,dt,shape)
    if k not in ('spatial','cell'):need(aa==bb,'changed actual source tensor '+k)
    if k=='spatial':changed+=sum(aa[i*w:(i+1)*w]!=bb[i*w:(i+1)*w] for i in range(N))
    if k=='cell':need(struct.unpack('<'+'q'*N,bb)==(180,)*N,'centered cell mismatch')
  n+=N
 need(n==len(rows)==iv['rows']==580 and r['all24_terminal'] is True and r['all580_td_and_labels_exact'] is True and r['old_checkpoint_rejected_before_model_load']=='checkpoint schema/source/IO','complete true labels')
 need(all(x['rotation_abs_error']==x['reflection_abs_error']==0 and x['sprites_outside_board_mask']==0 for x in rows) and r['world_v3_mirror_disagreements']==[] and r['hidden_twin_count']==44,'mathematical controls')
 opp=[(a,b) for a,b in itertools.combinations(rows,2) if a['mask_sha']==b['mask_sha'] and abs(a['bearing'])>=.18 and abs(b['bearing'])>=.18 and a['bearing']*b['bearing']<0];bearing=[a for a in rows if abs(a['bearing'])>=.18]
 oldalias=sum(a['old_spatial_cell_sha']==b['old_spatial_cell_sha'] for a,b in opp);newalias=sum(a['new_spatial_cell_sha']==b['new_spatial_cell_sha'] for a,b in opp)
 old=sum(a['old_world_dy']*a['bearing']>0 for a in bearing);new=sum(a['new_local_dy']*a['bearing']>0 for a in bearing);oldzero=sum(a['old_world_dy']==0 for a in bearing);newzero=sum(a['new_local_dy']==0 for a in bearing)
 want=r['opposite_bearing'];need((len(opp),oldalias,newalias,len(bearing),old,new,oldzero,newzero)==(want['opposite_same_mask'],want['old_spatial_alias'],want['new_spatial_alias'],want['bearing_label_rows'],want['old_world_dy_correct'],want['new_local_dy_correct'],want['old_world_dy_zero'],want['new_local_dy_zero']),'actual geometric direction census')
 return dict(schema='katatank-r85-converted-public-representation-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(rows=n,changed_spatial=changed,old_and_new_opposite_pairs=len(opp),old_spatial_alias=oldalias,new_spatial_alias=newalias,direction_rows=len(bearing),old_correct=old,new_correct=new,old_zero=oldzero,new_zero=newzero,all_nonspatial_same=True,full_rotation_mirror_error=0,hidden_twins=44,independent_coverage={k:iv[k] for k in ('wall_segment_sample_points','outline_sample_points','zone_segment_sample_points','visible_bullet_instances')},origin=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival',parameters='original public physical referee coordinates and rigid geometry; original V15 tensor shape, no inherited Baby weights')),scope='True converted source arrays preserve actual original PVT/TD and legal public inputs; representation evidence only, no trained weight or game claim. New grid local spatial alias improvement costs resolution; legacy global already contains local direction.',may_promote=False,open=[dict(id='EGOCENTRIC_ORIGINAL_V15_MATCHED_STUDENT',diagnosis='Actual 580 rows use fixed local tank center and facing, preserving all source labels and public mask. Space-only direction correct 102→201/250 but 49 still same-grid; this does not prove NN behavior. True all 580 transformed input row commitments required before training with new incompatible profile.',acceptance='Use explicitly approved new schema and alternate fixed immutable registry, actual same original sample plan/seed/weights initialization not inherited checkpoint, strong R86 explicit optimizer, original PVT loss and full genuine same-data comparison. Compare with old B4 pure NN development and fresh heldout only after positive gate; do not equate geometry with winning.')])
