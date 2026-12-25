"""Explicit-denominator metrics and cluster-aware exploratory statistics."""
from collections import Counter, defaultdict
import math
import random
from statistics import mean, median, stdev

LABELS = ('supported', 'unsupported', 'contradicted')


def ratio(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'value': numerator / denominator if denominator else None,
            'percent': 100 * numerator / denominator if denominator else None}


def percentile(values, p):
    if not values:
        return None
    data = sorted(values)
    position = (len(data)-1)*p
    lo, hi = math.floor(position), math.ceil(position)
    return data[lo] + (data[hi]-data[lo])*(position-lo)


def describe(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), mean=mean(values) if values else None,
                median=median(values) if values else None,
                standard_deviation=stdev(values) if len(values)>1 else None,
                p95=percentile(values, .95))


def classification_metrics(rows):
    """Only human-approved, completed classifications enter quality denominators."""
    approved = [r for r in rows if r.get('annotation_status') == 'approved'
                and r.get('expected_label') in LABELS]
    valid = [r for r in approved if r.get('completion_status') == 'complete'
             and not r.get('error') and r.get('predicted_label') in LABELS]
    matrix = [[sum(r['expected_label']==a and r['predicted_label']==b for r in valid)
               for b in LABELS] for a in LABELS]
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        gold = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        per_class[label] = {'precision': ratio(tp, predicted), 'recall': ratio(tp, gold),
            'f1': ratio(2*tp, gold+predicted), 'support': gold, 'predicted': predicted}
    complete_all = [r for r in rows if r.get('completion_status') == 'complete' and not r.get('error')]
    errors = [r for r in rows if r.get('error')]
    correct = sum(r['expected_label']==r['predicted_label'] for r in valid)
    unsafe = [r for r in valid if r['expected_label']!='supported']
    safe = [r for r in valid if r['expected_label']=='supported']
    tp = sum(r['predicted_label']!='supported' for r in unsafe)
    fp = sum(r['predicted_label']!='supported' for r in safe)
    fn = len(unsafe)-tp
    tn = len(safe)-fp
    def macro(metric):
        values = [per_class[label][metric]['value'] for label in LABELS]
        return {'value': mean(values) if all(v is not None for v in values) else None,
                'class_count': len(values), 'defined_classes': sum(v is not None for v in values),
                'note': 'Undefined class metrics are not silently filled with zero.'}
    weighted_terms = [(v['f1']['value'], v['support']) for v in per_class.values() if v['support']]
    weighted = (sum(value*n for value,n in weighted_terms)/len(valid)
                if valid and all(value is not None for value,n in weighted_terms) else None)
    return {'quality_status': 'human-approved subset only' if approved else 'pending human annotation',
        'selected_claims': len(rows), 'approved_claims': len(approved), 'scored_claims': len(valid),
        'class_order': list(LABELS), 'confusion_matrix': matrix, 'per_class': per_class,
        'accuracy': ratio(correct, len(valid)),
        'all_approved_attempts_correct_fraction': ratio(correct, len(approved)),
        'macro_precision': macro('precision'), 'macro_recall': macro('recall'), 'macro_f1': macro('f1'),
        'weighted_f1': {'value': weighted, 'claim_denominator': len(valid)},
        'completion_rate': ratio(len(complete_all), len(rows)), 'error_rate': ratio(len(errors), len(complete_all)+len(errors)),
        'false_acceptance_rate': ratio(fn, len(unsafe)), 'false_rejection_rate': ratio(fp, len(safe)),
        'unsupported_detection_rate': per_class['unsupported']['recall'],
        'contradicted_detection_rate': per_class['contradicted']['recall'],
        'binary_unsafe': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': ratio(tp, tp+fp), 'recall': ratio(tp, tp+fn),
            'f1': ratio(2*tp, 2*tp+fp+fn), 'accuracy': ratio(tp+tn, len(valid))}}


def cluster_interval(rows, statistic, *, cluster='source_document', samples=1000, seed=20261224):
    groups = defaultdict(list)
    for row in rows:
        groups[row[cluster]].append(row)
    keys = sorted(groups)
    point = statistic(rows) if rows else None
    result = {'estimate': point, 'cluster_unit': cluster, 'clusters': len(keys), 'bootstrap_samples': samples,
              'confidence': .95, 'lower': None, 'upper': None, 'valid_resamples': 0,
              'exploratory_only': len(keys)<10}
    if len(keys)<2 or point is None:
        return result
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        sample = [r for key in rng.choices(keys,k=len(keys)) for r in groups[key]]
        value = statistic(sample)
        if value is not None and math.isfinite(value):
            values.append(value)
    if values:
        result.update(lower=percentile(values,.025), upper=percentile(values,.975), valid_resamples=len(values))
    return result


def mcnemar_exact(pairs):
    """Two-sided exact conditional binomial test; repetitions are not independent pairs."""
    b = sum(a and not c for a,c in pairs)
    c = sum(c and not a for a,c in pairs)
    n = b+c
    p = min(1., 2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.
    return {'pairs':len(pairs), 'a_only':b, 'b_only':c, 'p_value':p if pairs else None,
            'warning':'Exploratory paired test; clustered/repeated outcomes must be aggregated first. '
                      'No automatic significance claim; account for multiple comparisons.'}


def cohen_kappa(pairs):
    if not pairs:
        return {'n':0,'kappa':None,'observed_agreement':None}
    n = len(pairs)
    agreement = sum(a==b for a,b in pairs)/n
    left, right = Counter(a for a,b in pairs), Counter(b for a,b in pairs)
    expected = sum(left[k]*right[k] for k in set(left)|set(right))/n**2
    return {'n':n,'observed_agreement':agreement,
            'kappa':(agreement-expected)/(1-expected) if expected!=1 else None}


RECOVERY_MODES = ('no_correction','query_refinement','verdictai')


def recovery_metrics(rows):
    result = {}
    for mode in RECOVERY_MODES:
        planned = [r for r in rows if r['mode']==mode]
        completed = [r for r in planned if r.get('completion_status')=='complete' and not r.get('error')]
        eligible = [r for r in planned if r.get('initial_eligible_failure') is True]
        eligible_done = [r for r in completed if r.get('initial_eligible_failure') is True]
        recovered = [r for r in eligible_done if r.get('accepted') and r.get('correction_attempted')]
        initially_reviewed = [r for r in planned if r.get('initial_accepted') is not None]
        all_failed = sum(bool(r.get('error')) for r in planned)
        def average(field):
            return describe([r.get(field) for r in completed])
        result[mode] = dict(planned=len(planned), completed=len(completed),
            initial_acceptance=ratio(sum(bool(r['initial_accepted']) for r in initially_reviewed),len(initially_reviewed)),
            final_acceptance=ratio(sum(bool(r.get('accepted')) for r in completed),len(completed)),
            answer_coverage_all_attempts=ratio(sum(bool(r.get('accepted')) for r in completed),len(planned)),
            failure_recovery_completed=ratio(len(recovered),len(eligible_done)),
            failure_recovery_all_attempts=ratio(len(recovered),len(eligible)),
            abstention=ratio(sum(not r.get('accepted') for r in completed),len(completed)),
            completion=ratio(len(completed),len(planned)), api_or_evaluation_error_rate=ratio(all_failed,len(completed)+all_failed),
            initial_groundedness=average('initial_groundedness'), final_groundedness=average('final_groundedness'),
            remaining_unsupported=average('unsupported'), remaining_contradicted=average('contradicted'),
            correction_attempts=average('correction_attempted'), retrieval_calls=average('retrieval_calls'),
            generation_calls=average('generation_calls'), evaluation_calls=average('evaluation_requests'),
            recovery_active_seconds=average('recovery_active_seconds'), recovery_wall_seconds=average('recovery_wall_seconds'),
            accounted_active_seconds=average('accounted_active_seconds'), accounted_wall_seconds=average('accounted_wall_seconds'))
        result[mode]['end_to_end_latency_component_accounted']=average('accounted_wall_seconds')
        relevant = [r for r in completed if r.get('benchmark_annotation_status')=='approved'
                    and r.get('expected_disposition')=='insufficient']
        result[mode]['abstention_on_approved_insufficient_questions'] = ratio(
            sum(not r.get('accepted') for r in relevant),len(relevant))
        unknown=sum(r.get('initial_accepted') is None for r in planned)
        result[mode]['unknown_initial_outcomes']=unknown
        result[mode]['recovery_all_attempts_conservative_bound']=ratio(len(recovered),len(eligible)+unknown)
        result[mode]['confidence_intervals']={field:cluster_interval(completed,
            lambda rs,f=field:mean(r[f] for r in rs if r.get(f) is not None)
                if any(r.get(f) is not None for r in rs) else None)
            for field in ('recovery_active_seconds','accounted_active_seconds')}
    grouped = defaultdict(dict)
    for row in rows:
        if row.get('completion_status')=='complete' and not row.get('error'):
            grouped[row['pair_id']][row['mode']] = row
    pairs = [g for g in grouped.values() if {'query_refinement','verdictai'}<=g.keys()]
    reductions = {}
    for label,field in [('retrieval','retrieval_calls'),('generation','generation_calls'),
                        ('active_latency','recovery_active_seconds'),('wall_latency','recovery_wall_seconds')]:
        base = sum(g['query_refinement'].get(field,0) for g in pairs)
        after = sum(g['verdictai'].get(field,0) for g in pairs)
        reductions[label] = {'baseline_total':base,'verdictai_total':after,'paired_cases':len(pairs),
                             **ratio(base-after,base)}
    result['paired_reductions'] = reductions
    successful = [g for g in pairs if g['query_refinement'].get('accepted') and g['verdictai'].get('accepted')]
    result['both_model_accepted_pairs'] = len(successful)
    result['both_accepted_latency_difference']=describe([
        g['verdictai']['recovery_active_seconds']-g['query_refinement']['recovery_active_seconds'] for g in successful])
    retry_free=[g for g in successful if all(
        not r.get('shared_cost',{}).get('failed_http_requests',0)
        and not r.get('recovery_cost',{}).get('failed_http_requests',0) for r in g.values())]
    result['retry_free_both_accepted_pairs']=len(retry_free)
    result['retry_free_both_accepted_latency_difference_ci']=cluster_interval([
        {'source_document':g['verdictai']['source_document'],
         'difference':g['verdictai']['recovery_active_seconds']-g['query_refinement']['recovery_active_seconds']}
        for g in retry_free],lambda rs:mean(r['difference'] for r in rs) if rs else None)
    paired_rows = [{'source_document':g['verdictai']['source_document'],
                    'difference':g['verdictai']['recovery_active_seconds']-g['query_refinement']['recovery_active_seconds']}
                   for g in pairs]
    result['paired_latency_difference_ci'] = cluster_interval(paired_rows,
        lambda rs:mean(r['difference'] for r in rs) if rs else None)
    # Conservative document aggregation retains correlated questions/repeats together.
    questions = defaultdict(list)
    for group in pairs:
        questions[group['verdictai']['source_document']].append(group)
    binary = [(all(g['query_refinement'].get('accepted') for g in group),
               all(g['verdictai'].get('accepted') for g in group)) for group in questions.values()]
    result['model_acceptance_mcnemar'] = mcnemar_exact(binary)
    result['model_acceptance_mcnemar']['aggregation']='All questions/repeats within each source document must be accepted.'
    result['quality_note'] = ('Acceptance/groundedness are model judgments. Human correctness is reported separately. '
                             'Accounted time is shared initialization plus recovery, not independent end-to-end timing.')
    return result
