"""Windows commit-memory checks and actionable model-loading errors."""
import ctypes
import os
from pathlib import Path


def available_commit_bytes():
    if os.name != 'nt':
        return None
    from ctypes import wintypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong) for name in (
                'total_physical', 'available_physical', 'total_commit',
                'available_commit', 'total_virtual', 'available_virtual', 'extended')]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.available_commit


def memory_error(model, available=None, checkpoint=None):
    details = ''
    if available is not None:
        details += f' Available Windows commit memory: {available / 1024**3:.2f} GiB.'
    if checkpoint is not None:
        details += f' Checkpoint size: {checkpoint / 1024**3:.2f} GiB (loading also needs overhead).'
    return RuntimeError(
        f'Insufficient Windows memory to load {model}.{details} '
        'Close memory-heavy applications or increase the Windows paging file '
        '(Advanced system settings > Performance Settings > Advanced > Virtual memory). '
        'Use a system-managed paging file with sufficient free disk space, restart Windows '
        'if requested, then run one app server and index the PDFs again. '
        'The configured model has not been replaced.')


def check_checkpoint_memory(source, model):
    """Reject clearly insufficient commit memory before mapping local weights."""
    available = available_commit_bytes()
    if available is None:
        return
    folder = Path(source)
    weights = [folder / name for name in ('model.safetensors', 'pytorch_model.bin')]
    size = next((path.stat().st_size for path in weights if path.is_file()), None)
    if size is not None and available < size:
        raise memory_error(model, available, size)


def is_paging_error(exc):
    return (getattr(exc, 'winerror', None) == 1455
            or '1455' in str(exc) or 'paging file is too small' in str(exc).lower())
