"""R97 explicitly reuses exact R92 numeric row/schedule commitments.
Only extra original player-soft loss authorization changes. Distinct registry
digest binds source, epsilon, exponent, head and coefficient; no relabel of
R92 itself, no opponent target or Go-specific objective.
"""
import hashlib,json
from katatank import course92_row_commitment as r92
SCHEMA='katatank-r97-r92-processed-player-soft-pvt-v1'
SOURCE='r92_verified_course16_processed_player_soft'
RECIPE=dict(base_registry=r92.REGISTRY_SHA,schema=SCHEMA,source=SOURCE,rows=857,steps=2040,batch=8,
            model='b4c32',optimizer='SGD',warmup=True,swa_period=96,
            target='actual_processed_int16_normalize_legal_epsilon_power_renormalize',
            epsilon=1e-7,power=.25,player_head=2,coefficient=8.,
            metrics_blob='ef32c0345743e222777e1765b1c73cc7418c5821',
            train_blob='a425910d96c0c7f66940e212b7c976bb1babf7d3',
            no_other_auxiliary=True)
REGISTRY_SHA=hashlib.sha256(json.dumps(RECIPE,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
FIELDS=r92.FIELDS
def registry():return r92.registry()
def check_source(data):
 if (data.get('schema'),data.get('source'))!=(SCHEMA,SOURCE):raise ValueError('R97 exact processed-player-soft source lock')
def validate_bound_rows(data,td,rows=None):
 check_source(data);return r92.validate_bound_rows(data,td,rows)
def validate_schedule(data,rows,samples_seen,batch_size):
 check_source(data);return r92.validate_schedule(data,rows,samples_seen,batch_size)
