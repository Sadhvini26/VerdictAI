"""Context-local helper invocation counts; excludes hidden synthesis/retry calls."""
from contextlib import contextmanager
from contextvars import ContextVar

_current = ContextVar('evaluation_helper_calls', default=None)


@contextmanager
def collect_helper_calls():
    calls = []
    token = _current.set(calls)
    try:
        yield calls
    finally:
        _current.reset(token)


def record_helper_call(model, max_tokens):
    calls = _current.get()
    if calls is not None:
        calls.append({'model': model, 'requested_max_tokens': max_tokens})
