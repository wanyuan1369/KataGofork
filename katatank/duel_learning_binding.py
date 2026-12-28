"""Pure metadata for the frozen root-versus-own augmentation transfer gate."""
import hashlib,json
LEARNING_REPAIR='subcell-root-own-transfer-v1'
MODES=('root-only','root-plus-own')
FEATURE='katatank-public-subcell-v2'
FIRE='locked-flight-2p-v3'
TRAIN_COMMIT='0230bd28542c97e9eaabf8eb709dc2fd788f4b4b'
TRAIN_TREE='d1f756fdc1c53a08bd56ac6f5604139a7b818c17'
WEIGHTS={'root-only':'9bb7ee2f1286d1fa014812d576e35e0d466b3ebf06631ce2089e3fe6a81c5971','root-plus-own':'4bdd0194f52cfad511fb1fae8147fda96701fb0c81261f676bfdd918e0af0763'}
INIT='1fc9d69573b0ddfe779294cafe3696fa52671c1647f3177d3dbe19585a0c4cb4'
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def binding(model_sha,source,mode):
 if mode not in MODES or source['fire_profile']!=FIRE:raise ValueError('unreviewed learning mode/profile')
 d=dict(schema='katatank-nn-learning-policy-v1',repair=LEARNING_REPAIR,model_sha256=model_sha,source_commit=source['commit'],source_tree=source['tree'],mode=mode,feature_schema=FEATURE,fire_profile=FIRE,preparation='fixed-scout',battle='greedy-legal-pure-nn')
 d['policy_sha256']=digest(d);return d
def tape_binding(bind,tape_sha,trace_sha):return digest(dict(policy_sha256=bind['policy_sha256'],tape_file_sha256=tape_sha,trace_sha256=trace_sha))
ARCHIVE_COMMIT='ed123545b4025f6b7c135a933e80d896c031462d'
ARCHIVE_TREE='1ca70196a4cd4daf5a4c38bec949c9bc501fb9b8'
ARCHIVE_SHA={'root-only':'d1f5b9a50c50c5425bdd29a3fdb7ec6a45e8ec3bdce1fdd557202ce443f882b0','root-plus-own':'9375ca6183444970a2faedcf6e08831bccc72eb76fdde50a18c666b6c09a46a8'}
def archive_row(raw,mode,audit_source):
 if raw['source']['commit']!=ARCHIVE_COMMIT or raw['source']['tree']!=ARCHIVE_TREE or raw['source']['dirty'] is not False or raw['model_sha256']!=WEIGHTS[mode] or raw['feature_schema']!=FEATURE or raw['prep_profile']!='fixed-scout' or raw['training_profile']!=FIRE or raw['profile_ablation'] is not False:raise ValueError('archive inference provenance')
 bind=binding(WEIGHTS[mode],raw['source'],mode)
 r=dict(raw,archive_original_sha256=ARCHIVE_SHA[mode],archive_ingest=True,audit_source=audit_source,learning_arm=mode,policy_binding=bind)
 if r['outcome']!='invalid':r['tape_policy_sha256']=tape_binding(bind,r['tape_file_sha256'],r['trace_sha256'])
 return r
