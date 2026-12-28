"""Scoped opt-in offline speed probe for the pinned primitive referee observation.
No persistent cache, no new fields, no policy change. Never decode outside bytes.
Default NativeArena observational deepcopy retained. Caller must use trusted
JSON-like internal referee state; not a general arbitrary-object copy API.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import marshal
from copy import deepcopy
_enabled=ContextVar('kt_offline_public_primitive_copy',default=False)
@contextmanager
def fast_public_observation(enabled):
    if type(enabled) is not bool:raise ValueError('explicit bool')
    if _enabled.get():raise RuntimeError('nested fast copy')
    token=_enabled.set(enabled)
    try:yield
    finally:_enabled.reset(token)

def copy_observation(value):
    if not _enabled.get():return deepcopy(value)
    # version 4 preserves references between mutable containers and the exact
    # IEEE bits/order of our primitive observations. Bytes are produced and
    # consumed in the same call. Any unsupported object falls back to the old
    # path; scope is restricted by the caller to pinned internal referee maps.
    try:return marshal.loads(marshal.dumps(value,4))
    except (TypeError,ValueError,OverflowError):return deepcopy(value)
