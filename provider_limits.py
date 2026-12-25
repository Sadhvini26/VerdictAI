"""Fail fast on provider throttling; experiment drivers can checkpoint and pause."""


class ProviderRateLimitPause(RuntimeError):
    pass


def raise_if_rate_limited(exc):
    """Inspect wrapped exceptions without exposing provider messages or credentials."""
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ProviderRateLimitPause):
            raise current
        response = getattr(current, 'response', None)
        status = getattr(current, 'status_code', getattr(response, 'status_code', None))
        if status == 429 or type(current).__name__ == 'RateLimitError':
            raise ProviderRateLimitPause(
                'Provider rate limit reached. Experiment paused; wait for the provider quota '
                'to reset before resuming with the same model and settings.') from exc
        current = current.__cause__ or current.__context__
