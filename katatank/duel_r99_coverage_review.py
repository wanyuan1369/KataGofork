import argparse,collections,json,hashlib
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from katatank.course92_row_commitment import REGISTRY_SHA
def derive(w,out):
    a=out/'report.json';q=json.loads(a.read_bytes());r=json.loads((out/'rows.json').read_bytes());reg=w/'r92-mix-fit/registry-proof.json'
    assert sha(reg)==q['registry_sha']==REGISTRY_SHA and sha(out/'new-spatial-only.npz')==q['new_spatial_sha'] and sha(out/'rows.json')==q['rows_sha']
    old=json.loads(reg.read_bytes());assert len(q['games'])==len(old['games'])==40 and len(r)==857
    idx={};start=0;check=collections.defaultdict(collections.Counter)
    for j,(g,h) in enumerate(zip(q['games'],old['games'])):
        assert g['archive']==h['archive'] and g['map']==h['map'] and g['seat']==h['seat'] and g['source_label_sha']==h['label'] and g['rows']==len(h['rows'])
        for i in range(g['rows']):
            z=r[start+i];assert z['archive']==h['archive'] and z['map']==h['map'] and z['seat']==h['seat'];idx[j,i]=z
            c=check[z['archive']];c['rows']+=1;c['wall_visits_total']+=z['wall_visit_count'];c['some_move_wall_rows']+=bool(z['wall_ids']);c['wall_visit_rows']+=z['wall_visit_count']>0;c['wall_policy_rows']+=z['wall_policy_mass']>0;c['chosen_wall_rows']+=z['chosen_wall_impeded'];c['wall_policy_mass_total']+=z['wall_policy_mass']
        start+=g['rows']
    assert {k:dict(v) for k,v in check.items()}==q['counts']
    c=collections.Counter()
    for j,ss in old['schedule']:
        for i in ss:
            x=idx[j,i];c['rows']+=1;c['wall_candidate']+=bool(x['wall_ids']);c['chosen_wall']+=x['chosen_wall_impeded'];c['wall_visit']+=x['wall_visit_count']>0;c['wall_visits_sum']+=x['wall_visit_count'];c['wall_target_mass']+=x['wall_policy_mass']
    assert c['rows']==16320 and c['wall_candidate']==1131 and c['chosen_wall']==527
    return dict(report_sha=sha(a),registry_sha=REGISTRY_SHA,raw=q['counts'],affected_unique_maps=len({x['map'] for x in r if x['wall_ids']}),affected_unique_games=len({(x['map'],x['seat']) for x in r if x['wall_ids']}),exposures=dict(c),decision='No blind repeat of existing old teacher source; only 31/857 unique rows from five maps expose wall-blocked 4-frame actions, 18 chose such action. New own wall-rich responsive teacher evidence needed. No training, promotion or universal safety claim.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();v=derive(a.workspace,a.out);(a.out/'coverage-review.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
