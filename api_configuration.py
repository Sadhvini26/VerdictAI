"""Load project configuration with explicit Groq credential precedence."""
import os

from dotenv import dotenv_values, load_dotenv


def load_project_environment(path):
    """Prefer an explicitly configured project key over an inherited stale key.

    Other environment variables retain normal python-dotenv precedence. Return
    only safe credential metadata; never the key itself.
    """
    values = dotenv_values(path)
    load_dotenv(path)
    source = 'process environment'
    if 'GROQ_API_KEY' in values:
        source = 'project .env'
        key = (values['GROQ_API_KEY'] or '').strip()
        if key:
            os.environ['GROQ_API_KEY'] = key
        else:
            os.environ.pop('GROQ_API_KEY', None)
    key = os.environ.get('GROQ_API_KEY', '')
    return {'source': source, 'configured': bool(key), 'last4': key[-4:] if key else None}
