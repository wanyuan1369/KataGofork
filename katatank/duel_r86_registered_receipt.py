"""Review explicitly bound registered optimizer / checkpoint source controls."""
import json
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.course80_row_commitment import REGISTRY_SHA
SCHEMA='katatank-r86-explicit-registered-training-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R86ExplicitRegisteredCourse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 prev=read(f['prev']);n=read(f['report']);old=read(f['old_fit']);need(prev['registry_sha']==REGISTRY_SHA==n['registry_sha'] and prev['source_corpus_sha']==n['source_corpus_sha'] and prev['source_order_sha']==n['source_order_sha'] and n['source']['dirty'] is False and n['full_replayed_rows']==580 and n['source_games']==24 and n['schedule_steps']==2040 and n['validated_exposures']==16320,'same actual verified corpus')
 need(n['after']==n['resumed'] and n['after']['samples']==48 and n['checkpoint_sha']==h('ckpt') and n['actual_positive_first_steps']==prev['actual_positive_first_steps'],'actual original six-step parity and checkpoint')
 q=n['negative_controls'];need(set(prev['negative_controls']).issubset(q) and len(q)==20,'missing controls')
 expected={
 'actual-unrelated-trained-optimizer-midcourse':'registered course requires explicit zero-sample or bound restored optimizer',
 'wrong-fresh-model-initialization':'registered course requires verified fresh initialization',
 'fresh-explicit-recipe-stripped-source':'registered course optimizer source lock',
 'uncommitted-timing-loss-injection':'registered course cannot consume uncommitted timing_batch',
 'fake-registered-sample-cursor':'registered optimizer cursor not authenticated by zero-step or checkpoint restore',
 'expected-original-file-sha-rejects-tampered-lock':'checkpoint external file SHA256 mismatch',
 'even-new-file-sha-cannot-omit-registry-lock':'registered checkpoint requires explicit bound metadata, expected registry and external file SHA256',
 'bound-checkpoint-no-expected-registry':'registered checkpoint requires explicit bound metadata, expected registry and external file SHA256',
 'expected-registry-no-external-sha':'registered checkpoint requires external exact file SHA256',
 'wrong-registered-optimizer-profile':'unregistered explicit course optimizer/profile',
 }
 need(all(q.get(k)==v for k,v in expected.items()) and h('ckpt')!=h('tamper'),'not independently distinguishable controls')
 return dict(schema='katatank-r86-explicit-registered-course-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(registry_sha=REGISTRY_SHA,actual_rows=580,steps=2040,exposures=16320,positive_exact_training_steps=6,negative_controls=q,source=n['source'],checkpoint_sha=h('ckpt'),origin=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival',parameter_origin='original V15 and original R80 register/optimizer contract, known public referee; negative uses actual prior own R75 data')),scope='Actual explicit R80 source-specific locked optimizer contract, externally expected SHA, immutable registry, no additional timing loss; true old non-course mid-run, fresh wrong state vs stripped source and checkpoint controls. No security claim for arbitrary Python edits or historical generic checkpoints, no new strength.',may_promote=False,open=[dict(id='EXPLICIT_NEW_REGISTERED_COURSE_VALIDATION',diagnosis='The known course16 source and optimizer entry is now explicitly bound from fresh seed or exact outer-SHA checkpoint, preserving original first six numerical updates and rejecting 20 actual negative inputs. Generic historical routes and future verified schema need explicit new bindings, not blanket trust.',acceptance='Every new data schema must supply explicit immutable registry with actual row/TD hashes and committed order, exact new profile/initializer and same strict trainer/checkpoint tests; reject incompatible old feature schema/weight, undeclared timing and source changes. Full independent controller approval and true standard opponent performance remain mandatory.')])
