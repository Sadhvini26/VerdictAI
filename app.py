"""Gradio application for the Legal Query RAG research prototype.

The application prefers an explicit abstention over an answer that is weakly
supported by the uploaded documents. It is research software, not legal advice.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any
from threading import Lock

import faiss
import gradio as gr
from api_configuration import load_project_environment
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever, RecursiveRetriever
from llama_index.core.schema import IndexNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.faiss import FaissVectorStore

from metadata_filter import (load_metadata_catalog, attach_metadata,
    extract_query_metadata, parse_explicit_filters, select_nodes)
from metadata_extraction import inspect_pdfs, approve_review
from retrieval_metrics import page_ids, unique_page_nodes, validate_k
from evaluation import evaluate_response
from context_sufficiency import assess_context
from prompt import custom_prompt
from query_agents import generate_ungrounded_answer, refine_query
from query_agents import _complete
from model_cache import model_source
from model_memory import check_checkpoint_memory, is_paging_error, memory_error
from query_decomposition import QueryPlan, decompose_query, merge_candidates
from legal_review_agent import Evidence, evaluate_legal, evidence_from_nodes, render_review
from failure_diagnosis import Diagnosis, diagnose, POLICY_VERSION
from claim_repair import retain_supported_claims, extract_source_answer, NoSupportedRepair
from provider_limits import raise_if_rate_limited
from diagnosis_latency import MeasuredEngine, compare_latency, render_latency
from research_policy import (
    QualityScores,
    QualityThresholds,
    run_feedback_loop,
)

ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = ROOT / ".runtime"
UPLOAD_DIR = RUNTIME_DIR / "uploads"

_credential_info = load_project_environment(ROOT / ".env")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
LOGGER = logging.getLogger("legal_query_rag")
LOGGER.info('Groq API key source: %s; last four characters: %s',
            _credential_info['source'], _credential_info['last4'] or 'not configured')

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_EVALUATOR_MODEL = os.getenv("OPENAI_EVALUATOR_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "avsolatorio/GIST-large-Embedding-v0"
)
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large")
MAX_REFINEMENTS = max(0, int(os.getenv("MAX_REFINEMENTS", "2")))
ALLOW_UNGROUNDED_FALLBACK = os.getenv(
    "ALLOW_UNGROUNDED_FALLBACK", "false"
).lower() in {"1", "true", "yes"}

THRESHOLDS = QualityThresholds(
    answer_relevance=float(os.getenv("MIN_ANSWER_RELEVANCE", "0.60")),
    context_relevance=float(os.getenv("MIN_CONTEXT_RELEVANCE", "0.50")),
    groundedness=float(os.getenv("MIN_GROUNDEDNESS", "0.60")),
)

query_engine: RetrieverQueryEngine | None = None
embed_model: HuggingFaceEmbedding | None = None
corpus_base_nodes = []
corpus_all_nodes = []
metadata_catalog = {}
_reranker_template: SentenceTransformerRerank | None = None
_reranker_load_lock = Lock()
_embedding_load_lock = Lock()


def get_reranker(top_n):
    """Load model weights once; give each engine its own processor settings."""
    global _reranker_template
    with _reranker_load_lock:
        if _reranker_template is None:
            # Assign only after a successful load so failures can be retried.
            source = model_source(RERANKER_MODEL)
            check_checkpoint_memory(source, RERANKER_MODEL)
            try:
                _reranker_template = SentenceTransformerRerank(top_n=1, model=source)
            except OSError as exc:
                if is_paging_error(exc):
                    raise memory_error(RERANKER_MODEL) from exc
                raise
        # A deep copy would duplicate the large CrossEncoder model in memory.
        return _reranker_template.model_copy(update={'top_n': top_n}, deep=False)


class HybridRetriever(BaseRetriever):
    """Union BM25 and dense results while removing duplicate nodes."""

    def __init__(self, vector_retriever: Any, bm25_retriever: Any) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        super().__init__()

    def _retrieve(self, query_bundle: Any, **kwargs: Any) -> list[Any]:
        sparse_nodes = self.bm25_retriever.retrieve(query_bundle, **kwargs)
        dense_nodes = self.vector_retriever.retrieve(query_bundle, **kwargs)
        unique_nodes: list[Any] = []
        seen: set[str] = set()
        for scored_node in sparse_nodes + dense_nodes:
            node_id = scored_node.node.node_id
            if node_id not in seen:
                unique_nodes.append(scored_node)
                seen.add(node_id)
        return unique_nodes


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing {name}. Copy .env.example to .env and add the required key."
        )
    return value


def _initialize_models() -> tuple[Groq, HuggingFaceEmbedding]:
    global embed_model
    llm = Groq(model=GROQ_MODEL, api_key=_require("GROQ_API_KEY"), max_retries=0)
    with _embedding_load_lock:
        if embed_model is None:
            source = model_source(EMBEDDING_MODEL, embedding=True)
            check_checkpoint_memory(source, EMBEDDING_MODEL)
            try:
                embed_model = HuggingFaceEmbedding(model_name=source)
            except OSError as exc:
                if is_paging_error(exc):
                    raise memory_error(EMBEDDING_MODEL) from exc
                raise
    Settings.llm = llm
    Settings.embed_model = embed_model
    return llm, embed_model


def _safe_pdf_paths(files: list[Any] | None) -> list[Path]:
    if not files:
        raise ValueError("Upload at least one PDF file.")
    paths = [Path(str(item)).resolve() for item in files]
    invalid = [path.name for path in paths if path.suffix.lower() != ".pdf"]
    missing = [path.name for path in paths if not path.is_file()]
    if invalid:
        raise ValueError(f"Only PDF files are supported: {', '.join(invalid)}")
    if missing:
        raise ValueError(f"Uploaded file is unavailable: {', '.join(missing)}")
    return paths


class UniquePagePostprocessor(BaseNodePostprocessor):
    page_k: int = 3

    def _postprocess_nodes(self, nodes, query_bundle=None):
        return unique_page_nodes(nodes, self.page_k)


def build_query_engine(base_nodes, all_nodes, embedding, page_k=3):
    validate_k(page_k)
    node_dict = {node.node_id: node for node in all_nodes}
    dimension = len(embedding.get_text_embedding("embedding dimension probe"))
    vector_store = FaissVectorStore(faiss_index=faiss.IndexFlatL2(dimension))
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    storage_context.docstore.add_documents(all_nodes)
    index = VectorStoreIndex(all_nodes, storage_context=storage_context)

    candidate_k = max(5, page_k * 3)
    top_k = min(candidate_k, len(all_nodes))
    dense = index.as_retriever(similarity_top_k=top_k)
    recursive_dense = RecursiveRetriever(
        "vector",
        retriever_dict={"vector": dense},
        node_dict=node_dict,
        verbose=False,
    )
    sparse = BM25Retriever.from_defaults(
        nodes=base_nodes, similarity_top_k=min(candidate_k, len(base_nodes))
    )
    hybrid = HybridRetriever(recursive_dense, sparse)
    reranker = get_reranker(top_n=2 * candidate_k)

    engine = RetrieverQueryEngine.from_args(
        retriever=hybrid,
        node_postprocessors=[reranker, UniquePagePostprocessor(page_k=page_k)],
        response_synthesizer=get_response_synthesizer(response_mode="compact"),
        streaming=False,
    )
    engine.update_prompts(
        {"response_synthesizer:text_qa_template": custom_prompt}
    )
    return engine


def retrieve_with_plan(engine, query: str, plan: QueryPlan, k: int, diagnostics=None):
    """Rerank merged evidence and reserve pages for each planned question."""
    bundle = QueryBundle(query_str=query)
    if not plan.subqueries:
        return engine.retrieve(bundle)
    retrieved_by_query = {}

    def retrieve_diverse(text):
        search_bundle = QueryBundle(query_str=text)
        retriever = engine.retriever
        if not isinstance(retriever, HybridRetriever):
            result = list(retriever.retrieve(search_bundle))
        else:
            sparse = retriever.bm25_retriever.retrieve(search_bundle)
            dense = retriever.vector_retriever.retrieve(search_bundle)
            # Preserve both hybrid branches when the merged pool is capped.
            result = []
            for index in range(max(len(sparse), len(dense))):
                if index < len(sparse):
                    result.append(sparse[index])
                if index < len(dense):
                    result.append(dense[index])
        retrieved_by_query[text] = result
        return result

    candidates = merge_candidates(
        query, plan, retrieve_diverse,
        max_candidates=2 * max(5, 3 * k),
    )
    if not candidates:
        return []
    if diagnostics is not None:
        diagnostics['candidate_pages'] = list(dict.fromkeys(page_ids(candidates)))
    ranked = get_reranker(top_n=len(candidates)).postprocess_nodes(
        candidates, query_bundle=bundle)
    if k == 1:
        return unique_page_nodes(ranked, k)

    # A small, fixed subquery budget limits extra cross-encoder work.
    allowed = {scored.node.node_id for scored in candidates}
    subquery_rankings = []
    for subquery in plan.subqueries:
        subset = []
        seen_ids = set()
        for scored in retrieved_by_query[subquery]:
            node_id = scored.node.node_id
            if node_id in allowed and node_id not in seen_ids:
                subset.append(scored)
                seen_ids.add(node_id)
                if len(subset) == min(8, 2 * k):
                    break
        if subset:
            reranked = get_reranker(top_n=len(subset)).postprocess_nodes(
                subset, query_bundle=QueryBundle(query_str=subquery))
            subquery_rankings.append(unique_page_nodes(reranked, k))

    selected, seen_pages = [], set()
    def add(scored):
        page = page_ids([scored])[0]
        if page not in seen_pages and len(selected) < k:
            selected.append(scored)
            seen_pages.add(page)

    if ranked:
        add(ranked[0])
    quota = (k - 1) // len(subquery_rankings) if subquery_rankings else 0
    positions = [0] * len(subquery_rankings)
    for _ in range(quota):
        for index, ranking in enumerate(subquery_rankings):
            while positions[index] < len(ranking):
                scored = ranking[positions[index]]
                positions[index] += 1
                if page_ids([scored])[0] not in seen_pages:
                    add(scored)
                    break
    for scored in ranked:
        add(scored)
    return selected


def review_metadata(files, use_groq):
    try:
        paths = _safe_pdf_paths(files)
        complete = None
        if use_groq:
            llm = Groq(model=GROQ_MODEL, api_key=_require("GROQ_API_KEY"), max_retries=0)
            complete = lambda prompt: llm.complete(prompt).text
        reviewed, state, warnings = inspect_pdfs(paths, load_metadata_catalog(), complete)
        status = "Review all fields before indexing. Unknown values may remain null."
        if warnings:
            status += "\n\n" + "\n".join(warnings)
        return json.dumps(reviewed, indent=2, ensure_ascii=False), state, False, status
    except Exception as exc:
        LOGGER.exception("Metadata extraction failed")
        return "", None, False, f"Metadata extraction failed: {exc}"


def process_pdf(files: list[Any] | None, reviewed_json="", review_state=None, confirmed=False) -> str:
    """Copy uploaded PDFs into runtime storage and build the hybrid index."""

    global query_engine, corpus_base_nodes, corpus_all_nodes, metadata_catalog
    try:
        paths = _safe_pdf_paths(files)
        files_by_name, approved = approve_review(paths, reviewed_json, review_state, confirmed)
        _, embedding = _initialize_models()
        if UPLOAD_DIR.exists():
            shutil.rmtree(UPLOAD_DIR)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        copied = []
        documents = []
        for name, data in files_by_name.items():
            destination = UPLOAD_DIR / name
            destination.write_bytes(data)
            copied.append(destination)
            pages = SimpleDirectoryReader(input_files=[str(destination)]).load_data(num_workers=1)
            for page in pages:
                page.metadata["file_name"] = name
                page.metadata["file_path"] = str(destination)
            documents.extend(pages)
        metadata_catalog = approved
        documents = attach_metadata(documents, metadata_catalog)
        base_nodes = SentenceSplitter(
            chunk_size=512, chunk_overlap=64
        ).get_nodes_from_documents(documents)
        if not base_nodes:
            raise ValueError("No extractable text was found in the uploaded PDFs.")

        all_nodes: list[Any] = []
        for base_node in base_nodes:
            for chunk_size in (128, 256):
                sub_nodes = SentenceSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=min(32, chunk_size // 4),
                ).get_nodes_from_documents([base_node])
                all_nodes.extend(
                    IndexNode.from_text_node(node, base_node.node_id)
                    for node in sub_nodes
                )
            all_nodes.append(IndexNode.from_text_node(base_node, base_node.node_id))

        corpus_base_nodes = base_nodes
        corpus_all_nodes = all_nodes
        query_engine = build_query_engine(base_nodes, all_nodes, embedding)
        return f"Indexed {len(copied)} document(s) into {len(base_nodes)} base chunks."
    except Exception as exc:
        LOGGER.exception("Document indexing failed")
        query_engine = None
        corpus_base_nodes = []
        corpus_all_nodes = []
        metadata_catalog = {}
        return f"Indexing failed: {exc}"


def _query_and_evaluate(query: str, engine=None, decompose=False, trace=None,
                        evaluator='openai') -> tuple[Any, QualityScores, str | None]:
    """Retrieve, check context, generate, then evaluate that exact response."""

    engine = engine if engine is not None else query_engine
    assert engine is not None
    bundle = QueryBundle(query_str=query)
    plan = decompose_query(query) if decompose else QueryPlan()
    nodes = retrieve_with_plan(engine, query, plan, k=3)
    if trace is not None:
        from dataclasses import asdict
        trace['evidence'] = [asdict(item) for item in evidence_from_nodes(nodes)] if nodes else []
    sufficient, reason = assess_context(query, nodes)
    if not sufficient:
        return None, QualityScores(), f'Insufficient context: {reason}'
    response = engine.synthesize(bundle, nodes)
    if evaluator != 'openai':
        raise ValueError('Unknown baseline evaluator.')
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        return response, QualityScores(), "OPENAI_API_KEY is missing"

    try:
        from trulens.providers.openai import OpenAI

        provider = OpenAI(
            model_engine=OPENAI_EVALUATOR_MODEL,
            api_key=openai_key,
        )
        scores = evaluate_response(provider, query, response)
        return response, scores, None
    except Exception as exc:
        raise_if_rate_limited(exc)
        LOGGER.exception("TruLens evaluation failed")
        return response, QualityScores(), str(exc)


def _source_list(response: Any) -> str:
    sources: list[str] = []
    seen: set[str] = set()
    for scored_node in getattr(response, "source_nodes", []) or []:
        metadata = getattr(scored_node.node, "metadata", {}) or {}
        name = metadata.get("file_name") or metadata.get("filename") or "uploaded PDF"
        page = metadata.get("page_label") or metadata.get("page_number")
        citation = f"{name}, page {page}" if page is not None else str(name)
        if citation not in seen:
            sources.append(citation)
            seen.add(citation)
    return "\n".join(f"- {source}" for source in sources[:5])


def _render(response: Any, scores: QualityScores, label: str) -> str:
    sources = _source_list(response)
    citation_text = f"\n\nSources retrieved:\n{sources}" if sources else ""
    return f"{label}\n\n{response}\n\nEvaluation: {scores.as_text()}{citation_text}"


def _retrieve_additional(engine, query: str, existing, page_k=6):
    """Search once more inside the same metadata-filtered engine."""
    candidates = engine.retriever.retrieve(QueryBundle(query_str=query))
    if not candidates:
        return list(existing), 0
    ranked = get_reranker(top_n=len(candidates)).postprocess_nodes(
        candidates, query_bundle=QueryBundle(query_str=query))
    seen = set(page_ids(existing))
    added = [item for item in unique_page_nodes(ranked, page_k)
             if page_ids([item])[0] not in seen]
    return [*existing, *added], len(added)


def _revise_legal_answer(question, draft, diagnosis, review, evidence, trace=None,
                         force_source=False):
    """Prefer supported claim text; use only exact excerpts for a fallback."""
    from dataclasses import asdict
    repair = retain_supported_claims(review, evidence)
    if repair is None or force_source or diagnosis.code == 'off_topic_answer':
        repair = extract_source_answer(
            lambda prompt: _complete(prompt, json_mode=True, max_tokens=1024),
            question, evidence)
    if trace is not None:
        trace.setdefault('repairs', []).append(asdict(repair))
    return repair.answer


def _query_with_legal_review(query: str, engine, decompose=False, trace=None,
                             allow_correction=True, initial=None, initial_review=None) -> str:
    """One review and at most one targeted correction in the filtered corpus."""
    evidence = ()
    review = None
    diagnosis = Diagnosis('evaluation_unavailable', 'abstain',
                          'Legal evidence evaluation did not complete.')
    actions = []
    if trace is not None:
        trace.update(accepted=False, error=None, initial_answer=None, final_answer=None,
                     assessments=[], actions=actions, policy_version=POLICY_VERSION)
    try:
        if initial is None:
            plan = decompose_query(query) if decompose else QueryPlan()
            nodes = retrieve_with_plan(engine, query, plan, k=3)
            sufficient, reason = assess_context(query, nodes)
        else:
            nodes = initial['nodes']
            sufficient, reason = initial['sufficient'], initial['reason']
        if trace is not None:
            from dataclasses import asdict
            trace['initial_evidence'] = [asdict(item) for item in evidence_from_nodes(nodes)] if nodes else []
        if trace is not None:
            trace.update(context_sufficient=sufficient, context_reason=reason)
        if not sufficient:
            if 'unavailable' in reason.lower():
                if trace is not None:
                    trace['error'] = 'context_assessment_unavailable'
                return ('### Evaluation unavailable\n\n' + reason + '\n\n'
                        '### Failure diagnosis and action\n\n'
                        'Context assessment failed; this is an evaluation error, '
                        'not a finding that the documents lack evidence. No answer was generated.')
            return (f'### Insufficient retrieved evidence\n\n{reason}\n\n'
                    '### Failure diagnosis and action\n\n'
                    'Missing evidence; answer generation stopped.')
        evidence = evidence_from_nodes(nodes)
        draft = (initial['draft'] if initial is not None
                 else str(engine.synthesize(QueryBundle(query_str=query), nodes))).strip()
        if not draft:
            raise ValueError('Answer generation returned no text.')
        if trace is not None:
            trace.update(initial_answer=draft, final_answer=draft)

        def review_answer(answer, current_evidence):
            if trace is not None:
                trace['stage'] = ('initial_claim_review' if not trace['assessments']
                                  else 'revised_claim_review')
                from dataclasses import asdict
                trace['final_answer'] = answer
                trace['evidence'] = [asdict(item) for item in current_evidence]
            result = evaluate_legal(
                lambda prompt: _complete(prompt, json_mode=True, max_tokens=4096),
                query, answer, current_evidence)
            if trace is not None:
                from dataclasses import asdict
                trace['final_answer'] = answer
                trace['evidence'] = [asdict(item) for item in current_evidence]
                trace['assessments'].append(asdict(result))
            return result

        if initial_review is None:
            review = review_answer(draft, evidence)
        else:
            review = initial_review
            if trace is not None:
                from dataclasses import asdict
                trace['evidence'] = [asdict(item) for item in evidence]
                trace['assessments'].append(asdict(review))
        diagnosis = diagnose(review, THRESHOLDS)
        if trace is not None:
            trace.update(accepted=diagnosis.action == 'accept', diagnosis=diagnosis.code,
                         initial_review_accepted=diagnosis.action == 'accept')
        if diagnosis.action == 'accept':
            heading = ('### The question contains a false premise' if diagnosis.code == 'premise_corrected'
                       else '### Answer accepted by the legal evidence evaluator')
            return (heading + '\n\n'
                    + draft + '\n\n' + render_review(review, evidence) + '\n\n'
                    '### Failure diagnosis and action\n\n'
                    + diagnosis.reason + ' No answer revision was needed.')

        initial_diagnosis = diagnosis

        if not allow_correction:
            return ('### Answer withheld by claim verification\n\n'
                    + render_review(review, evidence) + '\n\n'
                    'Verification-only experiment: correction is disabled. '
                    + diagnosis.reason)

        if diagnosis.action == 'retrieve':
            scores = QualityScores(review.answer_relevance,
                                   review.context_relevance, review.groundedness)
            search_query = refine_query(query, scores)
            if search_query.strip() and search_query.strip() != query:
                new_nodes, added = _retrieve_additional(engine, search_query, nodes)
                actions.append(f'Additional search in the same filtered corpus added {added} chunk(s).')
                if added:
                    current_evidence = evidence_from_nodes(new_nodes)
                    revised = _revise_legal_answer(query, draft, diagnosis, review,
                                                  current_evidence, trace, force_source=True)
                    review = review_answer(revised, current_evidence)
                    diagnosis = diagnose(review, THRESHOLDS)
                    evidence, draft = current_evidence, revised
                elif diagnosis.code == 'unsupported_claim':
                    draft = _revise_legal_answer(query, draft, diagnosis, review, evidence, trace)
                    actions.append('No new page was found; revised unsupported wording once.')
                    review = review_answer(draft, evidence)
                    diagnosis = diagnose(review, THRESHOLDS)
            else:
                actions.append('Query refinement produced no new search query.')
                if diagnosis.code == 'unsupported_claim':
                    draft = _revise_legal_answer(query, draft, diagnosis, review, evidence, trace)
                    actions.append('Revised unsupported wording once using existing passages.')
                    review = review_answer(draft, evidence)
                    diagnosis = diagnose(review, THRESHOLDS)
        elif diagnosis.action == 'revise':
            if trace is not None:
                trace['stage'] = 'answer_correction'
            draft = _revise_legal_answer(query, draft, diagnosis, review, evidence, trace)
            actions.append('Rebuilt the answer once from supported claims or validated source excerpts; no additional search.')
            review = review_answer(draft, evidence)
            diagnosis = diagnose(review, THRESHOLDS)

        action_text = '\n'.join(f'- {item}' for item in actions)
        if trace is not None:
            trace.update(accepted=diagnosis.action == 'accept', diagnosis=diagnosis.code)
        if diagnosis.action == 'accept':
            heading = ('### False premise corrected after answer revision'
                       if diagnosis.code == 'premise_corrected' else '### Answer accepted after correction')
            return (heading + '\n\n' + draft + '\n\n'
                    + render_review(review, evidence) + '\n\n'
                    '### Failure diagnosis and action\n\n'
                    + f'Initial: {initial_diagnosis.code} — {initial_diagnosis.reason}\n\n'
                    + action_text + f'\n\nFinal: {diagnosis.code}.')
        return ('### Answer withheld\n\nThe legal evidence review did not accept the answer. '
                'No unverified draft is presented as a document-grounded answer.\n\n'
                + render_review(review, evidence) + '\n\n'
                '### Failure diagnosis and action\n\n'
                + f'Initial: {initial_diagnosis.code} — {initial_diagnosis.reason}\n\n'
                + f'Final: {diagnosis.code} — {diagnosis.reason}\n\n' + action_text)
    except NoSupportedRepair:
        actions.append('The source-selection step returned no supported repair; withheld without further iteration.')
        if trace is not None:
            trace.update(accepted=False, error=None, diagnosis='no_supported_repair', final_answer=None)
        return ('### Answer withheld\n\nThe correction step could not assemble a supported answer. '
                'This is a policy abstention, not an infrastructure failure or proof that '
                'the complete documents lack an answer.\n\n'
                '### Failure diagnosis and action\n\n' + '\n'.join(actions))
    except Exception as exc:
        raise_if_rate_limited(exc)
        LOGGER.exception('Legal evidence review failed')
        if trace is not None:
            trace.update(accepted=False, error=type(exc).__name__)
            trace['error_details'] = {
                'stage': trace.get('stage', 'context_or_generation'),
                'type': type(exc).__name__,
                'message': str(exc)[:500] if isinstance(exc, (ValueError, TypeError, KeyError))
                           else 'Provider or library failure; see application log.'}
        return ('### Answer withheld\n\nLegal evidence evaluation was unavailable '
                f'({type(exc).__name__}).\n\n'
                '### Failure diagnosis and action\n\n'
                'evaluation_unavailable: no answer was accepted.')


def query_model(user_query: str, explicit_filters: str = "", decompose=False,
                legal_review=False) -> str:
    """Filter evidence, then run the retrieve-evaluate-refine loop."""

    if query_engine is None:
        return "Upload and index one or more PDFs before asking a question."
    query = (user_query or "").strip()
    if not query:
        return "Enter a legal question."

    try:
        filters = extract_query_metadata(query, metadata_catalog)
        filters.update(parse_explicit_filters(explicit_filters))
        base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
        LOGGER.info("Metadata filters=%s; eligible base chunks=%s/%s", filters, len(base), len(corpus_base_nodes))
        if not base:
            return f"Insufficient context: no documents match metadata filters {filters}."
        active_engine = (build_query_engine(base, children, embed_model)
                         if filters and len(base) != len(corpus_base_nodes) else query_engine)
    except Exception as exc:
        LOGGER.exception("Metadata filtering failed")
        return f"Metadata filtering failed: {exc}"

    if legal_review:
        return _query_with_legal_review(query, active_engine, decompose)

    outcome = run_feedback_loop(
        initial_query=query,
        run_once=lambda q: _query_and_evaluate(q, active_engine, decompose),
        refine=refine_query,
        thresholds=THRESHOLDS,
        max_refinements=MAX_REFINEMENTS,
    )

    if outcome.passed:
        return _render(outcome.response, outcome.scores, "Document-grounded response")

    if outcome.evaluation_error is not None:
        if outcome.response is None:
            return outcome.evaluation_error
        return _render(
            outcome.response,
            outcome.scores,
            "Evaluation unavailable; this answer is unverified and must not be treated as legal advice.",
        )

    if ALLOW_UNGROUNDED_FALLBACK:
        fallback = generate_ungrounded_answer(user_query)
        return (
            "Ungrounded model-only fallback (disabled by default). The uploaded "
            "documents did not support a satisfactory answer. Verify independently "
            f"and consult a qualified legal professional.\n\n{fallback}"
        )

    return _render(
        outcome.response,
        outcome.scores,
        "Insufficient document support. The system is abstaining; verify the sources and consult a qualified legal professional.",
    )


from retrieval_metrics import load_benchmark, validate_corpus, run_benchmark, render_report
from research_comparison import compare_retrieval, render_comparison, summarize
from decomposition_comparison import (
    compare_retrieval as compare_decomposition,
    render_comparison as render_decomposition,
)
from llama_index.core.schema import QueryBundle










def check_diagnosis_latency(query, explicit_filters='', repeats=1):
    """Time two recovery policies using the same draft and claim reviewer."""
    if query_engine is None:
        return 'Index PDFs before checking latency.', None
    query = (query or '').strip()
    if not query:
        return 'Enter a question for the latency check.', None
    try:
        from dataclasses import asdict
        from datetime import datetime, timezone
        filters = extract_query_metadata(query, metadata_catalog)
        filters.update(parse_explicit_filters(explicit_filters))
        base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
        if not base:
            return 'No documents match these filters; there is no recovery latency to measure.', None
        engine = (query_engine if len(base) == len(corpus_base_nodes)
                  else build_query_engine(base, children, embed_model))
        measured = MeasuredEngine(engine)
        def initialize():
            retrievals, generations = measured.retrieval_calls, measured.generation_calls
            nodes = retrieve_with_plan(measured, query, QueryPlan(), k=3)
            sufficient, reason = assess_context(query, nodes)
            if not sufficient:
                return {'error': 'context_assessment_unavailable' if 'unavailable' in reason.lower()
                        else 'No sufficient initial context; choose an answerable question.'}
            draft = str(measured.synthesize(QueryBundle(query_str=query), nodes)).strip()
            if not draft:
                return {'error': 'empty_answer'}
            evidence = evidence_from_nodes(nodes)
            review = evaluate_legal(lambda prompt: _complete(prompt, json_mode=True, max_tokens=4096),
                                    query, draft, evidence)
            return dict(nodes=nodes, sufficient=True, reason=reason, draft=draft, review=review,
                        evidence=[asdict(item) for item in evidence], assessment=asdict(review),
                        retrieval_calls=measured.retrieval_calls-retrievals,
                        generation_calls=measured.generation_calls-generations)
        def recover(mode, initial):
            retrievals, generations = measured.retrieval_calls, measured.generation_calls
            verdict = diagnose(initial['review'], THRESHOLDS)
            trace = {}
            if mode == 'targeted_diagnosis' or verdict.action == 'accept':
                _query_with_legal_review(query, measured, trace=trace, initial=initial,
                    initial_review=initial['review'], allow_correction=mode == 'targeted_diagnosis')
            else:
                review = initial['review']
                search = refine_query(query, QualityScores(review.answer_relevance,
                    review.context_relevance, review.groundedness))
                if not search.strip() or search.strip() == query:
                    trace = dict(accepted=False, error=None, diagnosis='refinement_unchanged',
                                 final_answer=initial['draft'], evidence=initial['evidence'])
                else:
                    nodes = retrieve_with_plan(measured, search, QueryPlan(), k=3)
                    sufficient, reason = assess_context(query, nodes)
                    draft = (str(measured.synthesize(QueryBundle(query_str=query), nodes)).strip()
                             if sufficient else '')
                    revised = dict(nodes=nodes, sufficient=sufficient, reason=reason, draft=draft)
                    _query_with_legal_review(query, measured, trace=trace, initial=revised,
                                            allow_correction=False)
            trace.update(retrieval_calls=measured.retrieval_calls-retrievals,
                         generation_calls=measured.generation_calls-generations,
                         correction_attempted=verdict.action != 'accept')
            return trace
        folder = RUNTIME_DIR / 'latency'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ('diagnosis-latency-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        def save(result):
            payload = dict(query=query, filters=filters, model=GROQ_MODEL,
                           policy_version=POLICY_VERSION, decomposition=False, **result)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
            temporary.replace(path)
        result = compare_latency(initialize, recover, int(repeats), checkpoint=save)
        return render_latency(result), str(path)
    except Exception as exc:
        LOGGER.exception('Diagnosis latency check failed')
        return f'Latency check unavailable ({type(exc).__name__}). No improvement can be inferred.', None


def benchmark_retrieval(benchmark_file=None, k=3):
    if query_engine is None:
        return "Index PDFs before running a benchmark."
    try:
        if isinstance(k, float) and k.is_integer():
            k = int(k)
        validate_k(k)
        benchmark = load_benchmark(benchmark_file)
        validate_corpus(UPLOAD_DIR, corpus_base_nodes, benchmark)
        baseline = query_engine if k == 3 else build_query_engine(
            corpus_base_nodes, corpus_all_nodes, embed_model, page_k=k)
        def retrieve(query, filtered):
            engine = baseline
            if filtered:
                filters = extract_query_metadata(query, metadata_catalog)
                base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
                if not base:
                    return []
                if len(base) != len(corpus_base_nodes):
                    engine = build_query_engine(base, children, embed_model, page_k=k)
            return engine.retrieve(QueryBundle(query_str=query))
        return render_report(run_benchmark(benchmark["cases"], retrieve, k=k), k=k)
    except Exception as exc:
        LOGGER.exception("Retrieval benchmark failed")
        return f"Retrieval benchmark failed: {exc}"


def benchmark_metadata_ablation(benchmark_file=None, k=3, repetitions=3):
    """Run a paired retrieval comparison and save every observation for review."""
    if query_engine is None:
        return 'Index PDFs before running an ablation.', None
    try:
        from datetime import datetime, timezone
        import hashlib

        k, repetitions = int(k), int(repetitions)
        validate_k(k)
        benchmark = load_benchmark(benchmark_file)
        validate_corpus(UPLOAD_DIR, corpus_base_nodes, benchmark)
        unfiltered = query_engine if k == 3 else build_query_engine(
            corpus_base_nodes, corpus_all_nodes, embed_model, page_k=k)
        filtered_engines = {}
        for case in benchmark['cases']:
            filters = extract_query_metadata(case['query'], metadata_catalog)
            base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
            key = frozenset(node.node_id for node in base)
            if key not in filtered_engines:
                filtered_engines[key] = (None if not base else unfiltered if len(base) == len(corpus_base_nodes)
                                         else build_query_engine(base, children, embed_model, page_k=k))

        def retrieve(query, filtered):
            engine = unfiltered
            if filtered:
                filters = extract_query_metadata(query, metadata_catalog)
                base, _ = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
                engine = filtered_engines[frozenset(node.node_id for node in base)]
            return engine.retrieve(QueryBundle(query_str=query)) if engine else []

        rows = compare_retrieval(benchmark['cases'], retrieve, k=k, repetitions=repetitions)
        report = render_comparison(rows, k, repetitions)
        output = {'method': 'paired metadata-filtering ablation', 'k': k, 'repetitions': repetitions,
                  'candidate_limit_per_retriever': max(5, 3*k),
                  'models': {'embedding': EMBEDDING_MODEL, 'reranker': RERANKER_MODEL},
                  'cases': benchmark['cases'],
                  'corpus_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in sorted(UPLOAD_DIR.glob('*.pdf'))},
                  'summary': summarize(rows), 'rows': rows}
        destination = RUNTIME_DIR / 'evaluations'
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / ('metadata-ablation-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
        return report, str(path)
    except Exception as exc:
        LOGGER.exception('Metadata ablation failed')
        return f'Metadata ablation failed: {exc}', None


def benchmark_decomposition(benchmark_file=None, k=4):
    """Compare original-query retrieval with optional decomposition on one index."""
    if query_engine is None:
        return 'Index PDFs before running a decomposition comparison.', None
    try:
        from datetime import datetime, timezone
        import hashlib

        k = int(k)
        validate_k(k)
        if benchmark_file:
            benchmark = load_benchmark(benchmark_file)
        else:
            indexed_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in UPLOAD_DIR.glob('*.pdf')
            }
            benchmark = None
            for name in ('decomposition_challenge_benchmark.json',
                         'decomposition_benchmark.json'):
                candidate = load_benchmark(ROOT / name)
                if candidate.get('sha256') == indexed_hashes:
                    benchmark = candidate
                    break
            if benchmark is None:
                raise ValueError(
                    'No bundled decomposition benchmark matches the indexed PDFs. '
                    'Upload a labelled benchmark JSON for this corpus.')
        validate_corpus(UPLOAD_DIR, corpus_base_nodes, benchmark)
        unfiltered = query_engine if k == 3 else build_query_engine(
            corpus_base_nodes, corpus_all_nodes, embed_model, page_k=k)
        engines = {}

        def prepare(query):
            filters = extract_query_metadata(query, metadata_catalog)
            base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
            if not base:
                return None
            key = frozenset(node.node_id for node in base)
            if key not in engines:
                engines[key] = (unfiltered if len(base) == len(corpus_base_nodes)
                                else build_query_engine(base, children, embed_model, page_k=k))
            return engines[key]

        def retrieve_for_comparison(engine, query, plan):
            diagnostics = {}
            nodes = retrieve_with_plan(engine, query, plan, k, diagnostics)
            return nodes, diagnostics

        rows = compare_decomposition(
            benchmark['cases'], prepare, retrieve_for_comparison,
            k=k, planner=decompose_query)
        report = render_decomposition(rows, k)
        output = {
            'method': 'paired query-decomposition with balanced subquery selection',
            'algorithm_version': '2026-12-16.1', 'k': k,
            'candidate_limit_per_retriever': max(5, 3 * k),
            'merged_rerank_candidate_limit': 2 * max(5, 3 * k),
            'models': {'embedding': EMBEDDING_MODEL, 'reranker': RERANKER_MODEL,
                       'planner': GROQ_MODEL},
            'cases': benchmark['cases'],
            'corpus_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(UPLOAD_DIR.glob('*.pdf'))},
            'rows': rows,
        }
        destination = RUNTIME_DIR / 'evaluations'
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / ('decomposition-ablation-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
        return report, str(path)
    except Exception as exc:
        LOGGER.exception('Decomposition comparison failed')
        return f'Decomposition comparison failed: {exc}', None


with gr.Blocks(title="Legal Query RAG") as demo:
    with gr.Tab("Application"):
        gr.Markdown("# Legal Query RAG")
        gr.Markdown(
            "Research prototype accompanying the IEEE Access paper. Upload PDFs, "
            "retrieve evidence, evaluate the answer, and refine the query when needed."
        )
        gr.Markdown(
            "**Important:** This system can be wrong and is not a substitute for "
            "professional legal advice. Do not upload confidential or privileged material."
        )
        with gr.Row():
            pdf_input = gr.Files(file_types=[".pdf"], label="PDF documents")
            upload_button = gr.Button("Confirm and index")
        upload_output = gr.Textbox(label="Index status", interactive=False)
        use_groq = gr.Checkbox(label="Allow Groq to read PDF excerpts for metadata extraction", value=False)
        extract_button = gr.Button("Extract metadata")
        metadata_review = gr.Textbox(label="Review and edit metadata (JSON)", lines=16)
        review_state = gr.State(None)
        confirmed = gr.Checkbox(label="I reviewed the metadata against the PDFs", value=False)
        review_status = gr.Textbox(label="Metadata review status", interactive=False, lines=4)
        extract_button.click(review_metadata, inputs=[pdf_input, use_groq],
                             outputs=[metadata_review, review_state, confirmed, review_status])
        pdf_input.change(lambda: ("", None, False, "Extract metadata for the current PDFs."),
                         outputs=[metadata_review, review_state, confirmed, review_status])
        metadata_review.input(lambda: False, outputs=confirmed)
        upload_button.click(process_pdf, inputs=[pdf_input, metadata_review, review_state, confirmed],
                            outputs=upload_output)
        user_query = gr.Textbox(label="Legal question")
        metadata_input = gr.Textbox(label="Optional explicit metadata filters (JSON)",
                                    placeholder='{"court": "Supreme Court", "year": 2017}')
        decompose_input = gr.Checkbox(label='Decompose complex questions (extra model call and searches)', value=False)
        legal_review_input = gr.Checkbox(
            label='Legal evidence evaluation and failure diagnosis (Groq; extra model calls)',
            value=True)
        gr.Markdown('Legal evidence review checks supplied passages, not legal correctness. '
                    'It may search or revise once; unresolved reviews withhold the answer.')
        submit_button = gr.Button("Ask")
        response_output = gr.Markdown()
        submit_button.click(query_model, inputs=[user_query, metadata_input, decompose_input,
                                                legal_review_input], outputs=response_output)
        user_query.submit(query_model, inputs=[user_query, metadata_input, decompose_input,
                                               legal_review_input], outputs=response_output)
        gr.Markdown("## Retrieval evaluation")
        gr.Markdown(
            'Upload a benchmark JSON for your indexed PDFs: '
            '`{"cases": [{"query": "Your question", "relevant": [["document.pdf", "1"]]}]}`. '
            'Label every relevant page for each question; use an empty list only when no page is relevant. '
            'Use the page labels shown in retrieved sources. Without a JSON file, the five-PDF synthetic benchmark is used.'
        )
        benchmark_file = gr.File(label="Labelled benchmark JSON (optional)", file_types=[".json"], type="filepath")
        benchmark_k = gr.Slider(minimum=1, maximum=20, value=3, step=1, label="Unique pages to retrieve (k)")
        benchmark_button = gr.Button("Run retrieval benchmark")
        benchmark_output = gr.Markdown()
        benchmark_button.click(benchmark_retrieval, inputs=[benchmark_file, benchmark_k], outputs=benchmark_output)
        gr.Markdown('## Research comparison')
        gr.Markdown('Compare retrieval with metadata filtering off and on using the same labelled questions. '
                    'Each run exports its raw page rankings and timings.')
        comparison_repeats = gr.Slider(minimum=1, maximum=5, value=3, step=1, label='Paired repeats')
        comparison_button = gr.Button('Run metadata comparison')
        comparison_output = gr.Markdown()
        comparison_file = gr.File(label='Raw comparison JSON')
        comparison_button.click(benchmark_metadata_ablation,
                                inputs=[benchmark_file, benchmark_k, comparison_repeats],
                                outputs=[comparison_output, comparison_file])
        gr.Markdown('### Query decomposition comparison')
        gr.Markdown('Compares the original query with the original plus planned subqueries on the same filtered index. '
                    'A blank benchmark file selects the matching bundled questions for the indexed PDFs. '
                    'Use k=6 for the challenge PDFs, which have questions with six relevant pages.')
        decomposition_k = gr.Slider(minimum=1, maximum=20, value=6, step=1, label='Unique pages for decomposition comparison (k)')
        decomposition_button = gr.Button('Run decomposition comparison')
        decomposition_output = gr.Markdown()
        decomposition_file = gr.File(label='Raw decomposition comparison JSON')
        decomposition_button.click(benchmark_decomposition, inputs=[benchmark_file, decomposition_k],
                                   outputs=[decomposition_output, decomposition_file])
        gr.Markdown('## Failure diagnosis latency check')
        gr.Markdown('Compare one query-refinement recovery with one targeted diagnosis recovery. '
                    'Both share the initial answer and claim review. Uses Groq calls; '
                    'this measures current recovery time and does not reproduce a paper baseline.')
        latency_query = gr.Textbox(label='Question for the latency check')
        latency_filters = gr.Textbox(label='Optional metadata filters (JSON)', value='')
        latency_repeats = gr.Slider(minimum=1, maximum=3, value=1, step=1, label='Paired timing repeats')
        latency_button = gr.Button('Compare recovery latency')
        latency_report = gr.Markdown()
        latency_export = gr.File(label='Measured timings, decisions and diagnostic drafts (JSON)')
        latency_button.click(check_diagnosis_latency,
            inputs=[latency_query, latency_filters, latency_repeats],
            outputs=[latency_report, latency_export])

    with gr.Tab("Research Evaluation"):
        import sys
        from research_evaluation_ui import build_research_tab
        build_research_tab(sys.modules[__name__])


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() in {"1", "true", "yes"},
        max_file_size=os.getenv("GRADIO_MAX_FILE_SIZE", "20mb"),
    )
