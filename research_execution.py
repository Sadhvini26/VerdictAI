"""Opt-in sequential HTTP budgeting, telemetry and JSON stage checkpoints.

No credentials, request headers or prompts are stored by the HTTP recorder.
Successful response bodies are cached privately for resumable research runs.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import importlib.metadata
import json
import random
import platform
import re
import subprocess
import time
from pathlib import Path

from provider_limits import ProviderRateLimitPause

ROOT = Path(__file__).resolve().parent
_active = ContextVar('research_request_controller', default=None)
_stage = ContextVar('research_request_stage', default='helper')
_scope = ContextVar('research_request_scope', default='initial')


class ResearchPause(ProviderRateLimitPause):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def safe_error(exc):
    return {'type': type(exc).__name__, 'message': 'Provider/library error; credentials and raw provider messages omitted.'}


def completion_override():
    controller = _active.get()
    return controller.complete if controller is not None else None


def record_operation(kind):
    controller = _active.get()
    if controller is not None:
        controller.state.setdefault('operation_events', []).append({'scope': _scope.get(), 'kind': kind})


@contextmanager
def request_stage(name):
    token = _stage.set(name)
    try:
        yield
    finally:
        _stage.reset(token)


def configured_settings():
    import os
    from api_configuration import load_project_environment
    load_project_environment(ROOT / '.env')
    defaults = dict(GROQ_MODEL='llama-3.3-70b-versatile',
        EMBEDDING_MODEL='avsolatorio/GIST-large-Embedding-v0', RERANKER_MODEL='BAAI/bge-reranker-large',
        MIN_ANSWER_RELEVANCE='0.60', MIN_CONTEXT_RELEVANCE='0.50', MIN_GROUNDEDNESS='0.60')
    return {k: os.getenv(k, v) for k, v in defaults.items()}


def metadata(dataset, settings, seed):
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    from failure_diagnosis import POLICY_VERSION
    return {'started_utc': datetime.now(timezone.utc).isoformat(), 'settings': settings,
        'python':platform.python_version(), 'platform':platform.platform(),
        'dataset_version': dataset.get('version'), 'dataset_status': dataset.get('dataset_status'),
        'document_hashes': {d['path']: d['sha256'] for d in dataset['documents']},
        'policy_version': POLICY_VERSION, 'random_seed': seed, 'git_commit': commit,
        'software': {p: importlib.metadata.version(p) for p in ('llama-index-core', 'openai',
                        'gradio', 'sentence-transformers', 'transformers', 'numpy',
                        'matplotlib', 'faiss-cpu', 'pypdf', 'torch', 'llama-index-llms-groq')},
        'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},
        'timing_note': 'Active processing excludes enforced pacing/backoff waits, includes network and local work. '
                       'Accounted shared-plus-recovery times are not independent deployment timings.'}


class RequestController:
    def __init__(self, state, save, *, max_requests=10, delay=2., retries=2,
                 max_wait=60., seed=20261224, transport=None, sleeper=time.sleep, clock=time.perf_counter):
        if max_requests < 0 or delay < 0 or retries < 0 or max_wait < 0:
            raise ValueError('Request budget, delay, retries and wait limit must be nonnegative.')
        self.state, self.save = state, save
        self.max_requests, self.delay, self.retries, self.max_wait = max_requests, delay, retries, max_wait
        self.random, self.sleeper, self.clock = random.Random(seed), sleeper, clock
        self.sent, self.wait_seconds, self.last_sent = 0, 0., None
        self.transport = transport
        self.client = None
        state.setdefault('http_attempts', [])
        state.setdefault('response_cache', {})
        state.setdefault('wait_events', [])

    def wait(self, seconds, reason):
        if seconds <= 0:
            return
        start = self.clock()
        self.sleeper(seconds)
        elapsed = self.clock() - start
        self.wait_seconds += elapsed
        self.state['wait_events'].append({'scope': _scope.get(), 'reason': reason, 'seconds': elapsed})
        self.save()

    def retry_after(self, headers):
        raw = headers.get('retry-after')
        if raw is None:
            resets=[]
            for unit in ('requests','tokens'):
                if headers.get('x-ratelimit-remaining-'+unit)=='0':
                    value=headers.get('x-ratelimit-reset-'+unit,'')
                    try:resets.append(float(value))
                    except ValueError:
                        parts=re.findall(r'([\d.]+)(h|m|s)',value)
                        if parts:resets.append(sum(float(n)*{'h':3600,'m':60,'s':1}[u] for n,u in parts))
            return max(resets) if resets else None
        try:
            return max(0., float(raw))
        except ValueError:
            try:
                return max(0., (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                return None

    def send(self, request):
        import httpx
        cache_key = digest([_scope.get(), request.content.decode('utf-8')])
        cached = self.state['response_cache'].get(cache_key)
        if cached is not None:
            return httpx.Response(200, json=cached, headers={'content-type': 'application/json'}, request=request)
        for attempt in range(self.retries + 1):
            if self.sent >= self.max_requests:
                raise ResearchPause('Configured maximum requests per invocation reached.')
            if self.last_sent is not None:
                self.wait(max(0., self.delay - (self.clock() - self.last_sent)), 'request_pacing')
            self.sent += 1
            self.last_sent = self.clock()
            record = {'scope': _scope.get(), 'stage': _stage.get(), 'attempt': attempt + 1,
                      'status': None, 'error': None, 'active_seconds': 0., 'usage': None}
            response = None
            try:
                response = self.transport.handle_request(request)
                response.read()
                record['status'] = response.status_code
                record['rate_headers'] = {k: v for k, v in response.headers.items()
                    if k.lower() == 'retry-after' or k.lower().startswith('x-ratelimit-')}
                try:
                    body = response.json()
                except ValueError:
                    body = {}
                if response.status_code < 400:
                    usage = body.get('usage')
                    record['usage'] = {k: v for k, v in (usage or {}).items()
                        if k in {'prompt_tokens', 'completion_tokens', 'total_tokens'} and type(v) is int} or None
                    self.state['response_cache'][cache_key] = body
                retryable = response.status_code in {408, 429, 500, 502, 503, 504}
            except (httpx.TransportError, OSError) as exc:
                body, retryable = {}, True
                record['error'] = type(exc).__name__
            record['active_seconds'] = self.clock() - self.last_sent
            message = str(body.get('error', {}).get('message', '')).lower()
            if record['status']==429:
                record['quota_scope']='daily' if any(term in message for term in
                    ('requests per day','tokens per day','(rpd)','(tpd)')) else 'request_or_token_window'
                record['retry_after_seconds']=self.retry_after(response.headers)
            self.state['http_attempts'].append(record)
            self.save()
            if not retryable:
                return response
            daily = any(term in message for term in ('requests per day', 'tokens per day', '(rpd)', '(tpd)'))
            wait = self.retry_after(response.headers) if response is not None else None
            wait = max(wait or 0., min(2. ** attempt + self.random.uniform(0., 1.), self.max_wait))
            if daily or attempt >= self.retries or wait > self.max_wait:
                raise ResearchPause('Provider quota/retry limit reached; partial research results saved.')
            if response is not None:
                response.close()
            self.wait(wait, 'provider_retry')
        raise ResearchPause('Retry budget exhausted.')

    def llm(self, model, *, template=None, json_mode=False, max_tokens=None):
        import os
        from llama_index.llms.groq import Groq
        kwargs = dict(model=model, api_key=os.environ.get('GROQ_API_KEY'), max_retries=0,
                      http_client=self.client)
        if template is None:
            kwargs.update(temperature=0. if json_mode else .2,
                max_tokens=max_tokens if max_tokens is not None else (1024 if json_mode else 512),
                additional_kwargs={'response_format': {'type': 'json_object'}} if json_mode else {})
        else:
            kwargs.update(temperature=template.temperature, max_tokens=template.max_tokens,
                          additional_kwargs=dict(template.additional_kwargs), timeout=template.timeout)
        return Groq(**kwargs)

    def complete(self, prompt, *, json_mode=False, max_tokens=None):
        import os
        text = prompt.lower()
        stage = ('query_refinement' if text.startswith('role: legal retrieval query editor') else
                 'context_assessment' if ('context-assessment' in text[:100] or text.startswith('read the question')
                                          or text.startswith('review this initial insufficiency')) else
                 'source_selection' if text.startswith('select ') else 'claim_evaluation')
        with request_stage(stage):
            return self.llm(os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile'),
                            json_mode=json_mode, max_tokens=max_tokens).complete(prompt).text

    @contextmanager
    def activate(self):
        import httpx
        controller = self
        underlying = self.transport or httpx.HTTPTransport()
        self.transport = underlying
        class Transport(httpx.BaseTransport):
            def handle_request(self, request):
                return controller.send(request)
            def close(self):
                underlying.close()
        self.client = httpx.Client(transport=Transport(), timeout=60.)
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)
            self.client.close()


class CheckpointRun:
    def __init__(self, path, kind, fingerprint, meta, *, resume=False):
        self.path = Path(path)
        if resume:
            self.state = read_json(path)
            if self.state['kind'] != kind or self.state['fingerprint'] != fingerprint:
                raise ValueError('Resume configuration, source code or inference dataset changed.')
        else:
            if self.path.exists():
                raise ValueError('Output already exists; choose --resume or a different output directory.')
            self.state = dict(kind=kind, fingerprint=fingerprint, metadata=meta, status='pending',
                              tasks={}, invocations=[])
        self.controller = None
        self.save()

    def save(self):
        self.state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(self.path, self.state)

    def task(self, key, fn):
        item = self.state['tasks'].setdefault(key, {'status': 'pending', 'attempts': [], 'cost': {
            'wall_seconds': 0., 'waiting_seconds': 0., 'active_seconds': 0., 'http_requests': 0,
            'evaluation_requests': 0, 'failed_http_requests': 0, 'token_usage': None}})
        if item['status'] in {'complete', 'failed'}:
            return item.get('result'), item['cost']
        token = _scope.set(key)
        start = time.perf_counter()
        waited = self.controller.wait_seconds
        position = len(self.state['http_attempts'])
        error = None
        try:
            value = fn()
            item.update(status='complete', result=value)
        except ResearchPause as exc:
            error = safe_error(exc)
            self.state['status'] = 'paused'
            raise
        except ProviderRateLimitPause as exc:
            error = safe_error(exc)
            self.state['status'] = 'paused'
            raise ResearchPause('Provider paused this stage.') from exc
        except Exception as exc:
            error = safe_error(exc)
            item.update(status='failed', result={'error': error})
        finally:
            wall = time.perf_counter() - start
            wait = self.controller.wait_seconds - waited
            calls = self.state['http_attempts'][position:]
            cost = item['cost']
            for name, value in [('wall_seconds', wall), ('waiting_seconds', wait),
                                ('active_seconds', max(0., wall-wait)), ('http_requests', len(calls)),
                                ('evaluation_requests', sum(r['stage'] == 'claim_evaluation' for r in calls)),
                                ('failed_http_requests', sum(r['error'] is not None or (r['status'] or 0) >= 400 for r in calls))]:
                cost[name] += value
            usages = [r['usage'] for r in calls if r['usage']]
            if usages:
                totals = cost['token_usage'] or {}
                for usage in usages:
                    for key, value in usage.items():
                        totals[key] = totals.get(key, 0) + value
                cost['token_usage'] = totals
            item['attempts'].append({'error': error, 'wall_seconds': wall, 'waiting_seconds': wait})
            _scope.reset(token)
            self.save()
        return item.get('result'), item['cost']

    @contextmanager
    def invocation(self, **options):
        self.controller = RequestController(self.state, self.save, **options)
        started = time.perf_counter()
        with self.controller.activate():
            try:
                yield self
            except ResearchPause:
                self.state['status'] = 'paused'
            finally:
                self.state['invocations'].append({'wall_seconds': time.perf_counter()-started,
                    'waiting_seconds': self.controller.wait_seconds, 'http_requests': self.controller.sent})
                self.save()
