"""Only previously used R92 8-map synthetic own development evaluation.
No new test-map generation, no sealed or official evaluation. Original R92
evaluate function source pinned, sole call difference explicit soft ckpt auth.
"""
import argparse,ast,hashlib,json,textwrap
from pathlib import Path
import katatank.duel_r92_eval as original
from katatank.duel_r97_soft_fit import REGISTRY_SHA,OLD_REGISTRY_SHA,RECIPE
from katatank.duel_r71_isolated_lineage import read,dump,require,setup
from katatank.duel_provenance import identity
from katatank.duel_r70_fire_coverage import sha
OLD_REG='f60a2145db0619393b26d9b6362a7200b079957249df383d175dc5920e1720f4'
OLD_MAP='e6d316a26cfb9bee8e0f4301377d8f11f50dff1be9a896a543d388e1cbc3dbe4'
OLD_REPORT='73aa02ea9ab772c8caca1bce428e31e6974cb3b0e7eaa95785698d81b3e7620f'
OLD_SUM='5243a97770f0d8b00862ece0f138dedb8b7b6241c5ac400c8d4b6c4ffe5f457c'
OLD_FIT='0bd30fe28c8b88c76ea0407d66e031285076bd617924f92baaf6d8963e771658'
RUNNER='c0301c3aca44b2d917345fa81920a379744463a49943ff5d269e5b0f5edbde67'
def register(w,out):
    d=w/'r92-mix-fit/eval';fit=w/'r97-soft-fit';old=read(d/'eval-registration.json');proof=read(fit/'fit.json')
    assert [sha(d/k) for k in ('eval-registration.json','test-maps.json','mixed/report.json','final-eval-summary.json')]==[OLD_REG,OLD_MAP,OLD_REPORT,OLD_SUM]
    assert sha(w/'r92-mix-fit/fit.json')==OLD_FIT and sha(Path(original.__file__))==RUNNER
    assert proof['source']==identity() and proof['registry_sha']==REGISTRY_SHA and proof['actual_samples']==16320 and proof['unique_rows']==857 and proof['full_resume'] and len(proof['steps'])==2040
    out.mkdir(exist_ok=False);(out/'test-maps.json').write_bytes((d/'test-maps.json').read_bytes());assert sha(out/'test-maps.json')==OLD_MAP
    rows=read(out/'test-maps.json');assert len(rows)==8 and [x['map_sha256'] for x in rows]==old['map_hashes']
    dump(out/'eval-registration.json',dict(source=identity(),schema=old['schema'],corpus_sha=sha(fit/'corpus.json'),corpus_file=str((fit/'corpus.json').relative_to(w)),train_map_hashes=old['train_map_hashes'],map_hashes=old['map_hashes'],test_map_sha=OLD_MAP,prior_used_R92_development_registration_sha=OLD_REG,prior_R92_mixed_report_sha=OLD_REPORT,prior_R92_summary_sha=OLD_SUM,original_eval_runner_sha=RUNNER,evaluation_wrapper_sha=sha(Path(__file__)),scope='Only previously used R92 eight maps x both seats. No new test or sealed geometry. Fixed scout, own independent public rival, pure raw NN, original C natural complete tape, any >100ms invalid. R92 historical control report pinned not replayed.'))
    b=read(d/'roster.json')['arms']['mixed'];c=dict(file=str((fit/'candidate.ckpt').relative_to(w)),sha=proof['candidate_sha'],fingerprint=proof['after']['raw'],config='b4c32',no_lr_warmup=False,feature_schema=old['schema'],registry_sha=REGISTRY_SHA,processed_player_soft=True)
    assert b['registry_sha']==OLD_REGISTRY_SHA and sha(w/b['file'])==b['sha'] and sha(w/c['file'])==c['sha']
    dump(out/'roster.json',dict(registration_sha=sha(out/'eval-registration.json'),corpus_sha=sha(fit/'corpus.json'),positive_gate_passed=True,base_arm='r92_old',arms={'r92_old':b,'soft':c},candidate_fit_sha=sha(fit/'fit.json'),qualification='actual exact fixed-dose training passed; no strength claim'))
def evaluate(w,out):
    path=Path(original.__file__);assert sha(path)==RUNNER
    text=path.read_text();tree=ast.parse(text);node=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='evaluate'];assert len(node)==1
    src=textwrap.dedent(''.join(text.splitlines(keepends=True)[node[0].lineno-1:node[0].end_lineno]));key='expected_registered_registry=item.get("registry_sha"),';assert src.count(key)==1
    src=src.replace(key,'expected_processed_player_soft=True,'+key)
    env=vars(original).copy();exec(compile(src,'R97_pinned_R92_eval_exact_soft_authorization','exec'),env)
    env['evaluate'](w,out,out/'roster.json','soft')
def summary(w,out):
    p=out/'soft/report.json';new=read(p);oldp=w/'r92-mix-fit/eval/mixed/report.json';assert sha(oldp)==OLD_REPORT;old=read(oldp);ro=read(out/'roster.json');assert new['source']==identity() and new['registration_sha']==sha(out/'eval-registration.json') and new['roster_sha']==sha(out/'roster.json')
    items=[]
    for x,y in zip(old['facts'],new['facts']):
        key=(x['index'],x['seat'],x['map'],x['game_seed']);assert key==(y['index'],y['seat'],y['map'],y['game_seed'])
        for row,folder in ((x,oldp.parent),(y,p.parent)):
            k=folder/f"{row['index']}-{row['seat']}";assert sha(str(k)+'-tape.json')==row['tape_sha'] and sha(str(k)+'-funnel.json')==row['funnel_sha']
        items.append(dict(index=x['index'],seat=x['seat'],map=x['map'],valid=[x['valid'],y['valid']],score=[x['score'],y['score']],hits=[x['hits'],y['hits']],shots=[x['shots'],y['shots']],self_hits=[x['self_hits'],y['self_hits']],pre_damage_windows=[x['pre_damage_certified'],y['pre_damage_certified']],same_tape=x['tape_sha']==y['tape_sha'],active_clean_win=[x['active_clean_win'],y['active_clean_win']]))
    assert len(items)==16 and len({(x['index'],x['seat']) for x in items})==16
    def summarize_facts(rows):
        v=[x for x in rows if x['valid']]
        return dict(total=len(rows),valid=len(v),wins=sum(x['score']==100 for x in v),draws=sum(x['score']==50 for x in v),losses=sum(x['score']==0 for x in v),shots=sum(x['shots'] for x in v),hits=sum(x['hits'] for x in v),self_hits=sum(x['self_hits'] for x in v),active_clean_wins=sum(x['active_clean_win'] for x in v),pre_damage_windows=sum(x['pre_damage_certified'] for x in v),invalid=[dict(index=x['index'],seat=x['seat'],max_ms=x['decision_ms']['max'],ticks=x['timeout_ticks']) for x in rows if not x['valid']],peak_ms=max(x['decision_ms']['max'] for x in rows))
    a,b=summarize_facts(old['facts']),summarize_facts(new['facts']);strict=[x for x in items if all(x['valid'])]
    result=dict(source=identity(),old_report_sha=OLD_REPORT,candidate_report_sha=sha(p),same_registration_map_sha=OLD_MAP,pairs=items,old=a,candidate=b,strict_pairs=len(strict),same_tape=sum(x['same_tape'] for x in items),new_active_clean_wins=sum(x['active_clean_win'][1] and not x['active_clean_win'][0] for x in strict),may_promote=False,scope='Previously used R92 development maps; old outcome historical retained, candidate natural actual C with same timing rule. No heldout or Baby. No promotion automatic, even if active improvement; require independent fresh evaluation later.')
    dump(out/'final-eval-summary.json',result);print('R97_EVAL',a,b,'strict',len(strict),'same',result['same_tape'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','eval','summary'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,eval=evaluate,summary=summary)[a.phase](a.workspace,a.out)
