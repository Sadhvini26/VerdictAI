import ast
from pathlib import Path

BLOCK = '''    # VERDICTAI_AGENT_START
    from legal_evaluation_agent import evaluate_legal, accepted, summary
    from llama_index.core.schema import QueryBundle
    try:
        bundle = QueryBundle(query_str=query)
        nodes = active_engine.retrieve(bundle)
        if not nodes:
            return "Insufficient context: no retrieved evidence."
        response = active_engine.synthesize(bundle, nodes)
        assessment = evaluate_legal(Settings.llm.complete, query, str(response),
                                    [n.node.get_content() for n in nodes])
        if not accepted(assessment, THRESHOLDS.context_relevance, THRESHOLDS.answer_relevance):
            return "Unable to provide a verified document-grounded answer." + summary(assessment)
        scores = QualityScores(answer_relevance=assessment.answer_relevance,
                               context_relevance=assessment.context_relevance,
                               groundedness=assessment.groundedness)
        return _render(response, scores, "Document-grounded response (Groq claim evaluation; not legal advice)") + summary(assessment)
    except Exception:
        LOGGER.exception("Legal evaluation pipeline failed")
        return "Unable to provide a verified answer: retrieval, generation or evaluation unavailable."
    # VERDICTAI_AGENT_END
'''

def patch(source):
    funcs=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='query_model']
    if len(funcs)!=1 or 'VERDICTAI_AGENT_START' in source or 'from explainable_retrieval import' in source:
        raise ValueError('Unexpected application or already patched')
    f=funcs[0]; lines=source.splitlines(keepends=True); old=''.join(lines[f.lineno-1:f.end_lineno]); anchor='    outcome = run_feedback_loop('
    if old.count(anchor)!=1 or 'active_engine =' not in old:
        raise ValueError('Expected metadata-enabled app with original feedback loop; restore app.step7.py.bak if earlier failure patch was applied.')
    new=''.join(lines[:f.lineno-1])+old[:old.index(anchor)]+BLOCK+''.join(lines[f.end_lineno:]); ast.parse(new); return new

if __name__=='__main__':
    p=Path('app.py'); b=Path('app.before_legal_agent.py.bak')
    if b.exists(): raise SystemExit('Backup exists; no changes made')
    old=p.read_text(encoding='utf-8'); new=patch(old); b.write_text(old,encoding='utf-8'); p.write_text(new,encoding='utf-8'); print('Patched app.py; backup:',b)
