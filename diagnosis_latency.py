"""Small paired timing diagnostic for two bounded answer-recovery policies."""
from statistics import mean, median
from time import perf_counter

from evaluation_usage import collect_helper_calls
from provider_limits import ProviderRateLimitPause, raise_if_rate_limited

MODES = ('query_refinement', 'targeted_diagnosis')


class MeasuredEngine:
    def __init__(self, engine):
        self.engine = engine
        self.retrieval_calls = 0
        self.generation_calls = 0

    def retrieve(self, *args, **kwargs):
        self.retrieval_calls += 1
        return self.engine.retrieve(*args, **kwargs)

    def synthesize(self, *args, **kwargs):
        self.generation_calls += 1
        return self.engine.synthesize(*args, **kwargs)

    @property
    def retriever(self):
        measured = self
        class RawRetriever:
            def retrieve(self, *args, **kwargs):
                measured.retrieval_calls += 1
                return measured.engine.retriever.retrieve(*args, **kwargs)
        return RawRetriever()


def compare_latency(initialize, recover, repeats=1, checkpoint=None, timer=perf_counter):
    """Share initialization, alternate policy order, retain errors and stop on 429."""
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError('Use one to three paired repeats.')
    result = {'status': 'running', 'rows': [], 'errors': []}
    def save():
        if checkpoint:
            checkpoint(result)
    for repeat in range(repeats):
        started = timer()
        try:
            with collect_helper_calls() as shared_calls:
                initial = initialize()
            if initial.get('error'):
                raise ValueError(initial['error'])
        except Exception as exc:
            result['errors'].append({'repeat': repeat + 1, 'stage': 'initialization',
                                     'type': type(exc).__name__,
                                     'detail': str(exc)[:500] if isinstance(exc, ValueError)
                                               else 'Provider or library failure.'})
            result['status'] = 'stopped'
            try:
                raise_if_rate_limited(exc)
            except ProviderRateLimitPause:
                result['status'] = 'rate_limited'
            save()
            return result
        shared_seconds = timer() - started
        order = MODES if repeat % 2 == 0 else tuple(reversed(MODES))
        for mode in order:
            started = timer()
            quota = False
            try:
                with collect_helper_calls() as calls:
                    outcome = recover(mode, initial)
                if type(outcome.get('accepted')) is not bool:
                    raise ValueError('Recovery returned no acceptance decision.')
            except Exception as exc:
                try:
                    raise_if_rate_limited(exc)
                except ProviderRateLimitPause:
                    quota = True
                outcome = {'accepted': False, 'error': type(exc).__name__}
            seconds = timer() - started
            result['rows'].append({**outcome, 'repeat': repeat + 1, 'mode': mode,
                'initial_answer': initial.get('draft'), 'evidence': initial.get('evidence', []),
                'initial_assessment': initial.get('assessment'),
                'shared_seconds': shared_seconds, 'recovery_seconds': seconds,
                'accounted_seconds': shared_seconds + seconds,
                'helper_calls': len(shared_calls) + len(calls),
                'shared_retrieval_calls': initial.get('retrieval_calls', 0),
                'shared_generation_calls': initial.get('generation_calls', 0)})
            save()
            if quota:
                result['status'] = 'rate_limited'
                save()
                return result
    result['status'] = 'complete'
    save()
    return result


def render_latency(result):
    groups = {}
    for row in result['rows']:
        groups.setdefault(row['repeat'], {})[row['mode']] = row
    valid = [group for group in groups.values()
             if set(group) == set(MODES) and not any(r.get('error') for r in group.values())]
    lines = [f"Completed error-free pairs: {len(valid)}. Status: {result['status']}.",
        'Both policies share the initial draft, evidence and claim assessment; each can correct once. '
        'Decomposition and index construction are excluded. Order alternates across repeats.',
        'Times are component-accounted, not independent end-to-end timings. Helper calls exclude '
        'synthesis internals and SDK retries. Acceptance is the model verdict, not a quality score.']
    if not valid:
        lines.append('No valid paired timing comparison is available. See the saved diagnostics.')
        return '\n\n'.join(lines)
    lines.append('| Measure | Query refinement | Targeted diagnosis |\n|---|---:|---:|')
    for label, field in [('Mean recovery seconds', 'recovery_seconds'),
                         ('Mean accounted seconds', 'accounted_seconds'),
                         ('Mean recovery retrievals', 'retrieval_calls'),
                         ('Mean recovery generations', 'generation_calls'),
                         ('Mean helper calls', 'helper_calls')]:
        values = [mean(group[mode].get(field, 0) for group in valid) for mode in MODES]
        lines[-1] += f'\n| {label} | {values[0]:.3f} | {values[1]:.3f} |'
    delta = median(group[MODES[1]]['recovery_seconds'] - group[MODES[0]]['recovery_seconds']
                   for group in valid)
    lines.append(f'Median paired recovery change (diagnosis minus refinement): {delta:+.3f} seconds. '
                 'Negative means faster diagnosis on these runs; positive means slower.')
    for mode in MODES:
        accepted = sum(group[mode]['accepted'] for group in valid)
        lines.append(f'{mode}: {accepted}/{len(valid)} accepted by the reviewer.')
    if any(group[mode]['accepted'] != group[MODES[0]]['accepted']
           for group in valid for mode in MODES):
        lines.append('Acceptance differs between policies. A faster abstention is not evidence of '
                     'faster successful answering; inspect final answers and evidence.')
    if not any(group[mode].get('correction_attempted') for group in valid for mode in MODES):
        lines.append('No recovery was needed. This run does not exercise diagnosis savings.')
    if len(valid) < len(groups) or result['errors']:
        lines.append('Incomplete or failed pairs are retained in JSON and excluded from timing averages.')
    return '\n\n'.join(lines)
