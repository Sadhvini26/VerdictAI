"""Bounded, deterministic decisions after model-assisted legal evaluation."""

from dataclasses import dataclass

from legal_review_agent import LegalReview
from research_policy import QualityThresholds

POLICY_VERSION = '2026-12-21.2'


@dataclass(frozen=True)
class Diagnosis:
    code: str
    action: str  # accept, retrieve, revise, or abstain
    reason: str


def diagnose(review: LegalReview | None, thresholds: QualityThresholds,
             error: str | None = None) -> Diagnosis:
    if error is not None or review is None:
        return Diagnosis('evaluation_unavailable', 'abstain',
                         'Legal evidence evaluation did not complete.')
    statuses = {claim.status for claim in review.claims}
    if not review.context_sufficient:
        return Diagnosis('missing_evidence', 'retrieve',
                         'The evidence does not answer every part of the question.')
    if 'contradicted' in statuses:
        return Diagnosis('contradicted_claim', 'revise',
                         'At least one answer claim conflicts with retrieved evidence.')
    if any(c.status == 'unsupported' and c.reason.startswith('Causality/absence audit:')
           for c in review.claims):
        return Diagnosis('unsupported_relationship', 'revise',
                         'Remove the causal connection or absence assertion rejected by the audit.')
    if 'unsupported' in statuses or review.groundedness < thresholds.groundedness:
        if review.context_relevance >= thresholds.context_relevance:
            return Diagnosis('unsupported_claim', 'revise',
                             'Context is sufficient and relevant; repair unsupported answer text before searching again.')
        return Diagnosis('unsupported_claim', 'retrieve',
                         'At least one answer claim lacks verified passage support.')
    if review.claims and review.premise_correction is not None:
        return Diagnosis('premise_corrected', 'accept',
                         'All claims are supported and the evidence-backed correction resolves the question.')
    if review.context_relevance < thresholds.context_relevance:
        return Diagnosis('weak_context', 'retrieve',
                         'The retrieved context relevance is below the configured threshold.')
    if review.answer_relevance < thresholds.answer_relevance:
        return Diagnosis('off_topic_answer', 'revise',
                         'The answer relevance is below the configured threshold.')
    return Diagnosis('supported', 'accept', 'All evaluated claims and thresholds passed.')
