"""One actual R87 source step under newly explicit component telemetry."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from katatank.duel_r87_ego_fit import corpus,batch,BS,SEED
from katatank.duel_r87_admission import SCHEMA
from katatank.duel_r71_isolated_lineage import read,dump,require
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.duel_provenance import identity
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();w=a.workspace
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 plan,x=corpus(w);order=read(w/'r80-capacity/sample-order.json');old=read(w/'r87-ego-fit/fit.json')
 j,ids=order[0];torch.manual_seed(SEED);t=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course=SCHEMA)
 met=t.step(batch(x[j],ids),x[j]['td'][ids],np.arange(BS));g={k:float(v.grad.detach().norm()) if v.grad is not None else 0. for k,v in t.model.named_parameters()};r=old['steps'][0]
 require(all(met[k]==v for k,v in r['metrics'].items() if k in met) and g==r['gradients'],'actual historical first step differs')
 require(all(k in met for k in ('policy_loss_sum','value_loss_sum','td_loss_sum')),'registered component telemetry still missing')
 a.out.parent.mkdir(exist_ok=True,parents=True);dump(a.out,dict(source=identity(),origin='R87 actual new profile fixed source rows',first_step=met,gradient_norm_count=len(g),historical_common_metrics_equal=True,historical_gradient_norms_equal=True,scope='single true initial step diagnostic; new P/V/TD components now present. No full new training or games.'))
 print('R91_EGO_METRICS',met)
