"""Explicit immutable training recipes, never caller-declared arbitrary source.

Add new verified course schemas only through reviewed exact registry modules.
A historical generic trainer/checkpoint is not silently upgraded to this path.
"""
def binding(schema):
 if schema=='katatank-r80-conditional-course16-pvt-v1':
  from katatank import course80_row_commitment as m
  return m,'conditional_responsive_marginal_search_course16'
 if schema=='katatank-r87-verified-egocentric-course16-pvt-v1':
  from katatank import course87_row_commitment as m
  return m,'r79_verified_label_preserving_ego_reencoding'
 if schema=='katatank-r92-two-source-conditional-course16-pvt-v1':
  from katatank import course92_row_commitment as m
  return m,'r79_r90_verified_own_conditional_marginal_search'
 if schema=='katatank-r97-r92-processed-player-soft-pvt-v1':
  from katatank import course97_row_commitment as m
  return m,m.SOURCE
 raise ValueError('unregistered explicit course schema')
def profile(schema,model,batch,lr,swa,optimizer,auxiliary,trajectory_auxiliary,optimistic,soft,no_warmup):
 from katatank.nn_model import tank_model_config
 from katatank.nn_features import FEATURE_SCHEMA
 m,_=binding(schema);is_soft=schema.startswith('katatank-r97-');name=next((x for x in ('b2c16','b4c32') if model.config==tank_model_config(x)),None)
 if name is None or batch!=8 or lr!=1. or swa!=96 or optimizer!='SGD' or auxiliary or trajectory_auxiliary or optimistic or type(soft)!=bool or soft!=is_soft or type(no_warmup)!=bool or FEATURE_SCHEMA!=('katatank-public-egocentric19-v1' if schema.startswith('katatank-r87-') else 'katatank-public-subcell-v2') or (schema.startswith(('katatank-r87-','katatank-r92-','katatank-r97-')) and (name!='b4c32' or no_warmup)):
  raise ValueError('unregistered explicit course optimizer/profile')
 init={"b2c16":"db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5","b4c32":"ed724336899777fec2677b5ac63d1e4eea5dc06fe1a4ef483881118f3469c997"}
 if schema.startswith('katatank-r87-'):init['b4c32']='00443673399fc39adc036104cf5d7e48c178dbe9da205024c729c6789caae32e'
 result=dict(schema=schema,registry_sha=m.REGISTRY_SHA,model=name,initial_fingerprint=init[name],batch=batch,lr_scale=lr,swa_period=swa,optimizer=optimizer,no_lr_warmup=no_warmup,feature_schema=FEATURE_SCHEMA)
 if is_soft:result.update(processed_player_soft=True,loss_recipe=m.RECIPE)
 return result
def source_metadata(data):
 return any(k in data for k in ('course_row_ids','course_label_sha','course_map_sha','course_batch_receipt_sha','course_converted_sha','course_archive','course_root_sha','course_root_tick'))
def exact_source(data,schema):
 _,source=binding(schema)
 return (data.get('schema'),data.get('source'))==(schema,source)
