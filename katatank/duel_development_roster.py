"""Bind native-development scope to a previously reserved offline roster.
No geometry/starting positions, seeds or blind maps are disclosed here.
This is a developmental fixed corpus, not an official-site equivalence proof.
"""
import hashlib,json
SCOPE='Baby-native-development'
ORIGINAL_EIGHT_DOUBLE_SEAT='f39882bb25c14d6fa212510d7d969df24d96fab68c0bfb5d8dc27ee53c336791'
def fingerprint(keys):
 rows=[list(k) for k in keys]
 if any(len(k)!=4 or k[3] not in (0,1) for k in rows):raise ValueError('invalid roster key')
 return hashlib.sha256(json.dumps(sorted(rows),ensure_ascii=True,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def require(scope,keys):
 rows=list(keys);fp=fingerprint(rows)
 if scope==SCOPE and (len(rows)!=16 or fp!=ORIGINAL_EIGHT_DOUBLE_SEAT):
  raise ValueError('not the 8 registered original starts and their reversed seats; a generated near-start curriculum cannot satisfy this gate')
 return dict(scope=scope,registered_original_starts=(scope==SCOPE and len(rows)==16 and fp==ORIGINAL_EIGHT_DOUBLE_SEAT),roster_sha256=fp)
