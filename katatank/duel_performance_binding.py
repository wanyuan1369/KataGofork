"""Pure provenance for the scoped public certificate-cache ablation."""
import hashlib,json
from katatank.duel_hybrid_binding import binding
PERFORMANCE_REPAIR='per-decision-public-cert-cache-v2'
HISTORICAL_SHA='a855acbefa330c993b9562532839e575fd7f5268709cce51d6a6f1ede797ea18'
HISTORICAL_COMMIT='c17d9e06061fadad44c4c77c8af822a5142405cd'
HISTORICAL_VALID=15
HISTORICAL_DECISIONS=3915
def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def performance_binding(model_sha,source,decision_cache,style='sniper',chassis=None,timing_head_sha256=None):
    if decision_cache not in ('on','off'):raise ValueError('explicit cache arm required')
    d=binding(model_sha,source,style,chassis,timing_head_sha256);d.pop('policy_sha256')
    d.update(schema='katatank-performance-policy-v1',repair=PERFORMANCE_REPAIR,decision_cache=decision_cache)
    d['policy_sha256']=digest(d)
    return d
def tape_binding(bind,tape_sha,trace_sha):
    return digest(dict(policy_sha256=bind['policy_sha256'],tape_file_sha256=tape_sha,trace_sha256=trace_sha))
