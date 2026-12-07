"""Shared fail-stop and request ledger for resumable experiment runs.

No prompts, sampling settings, predictions, or scoring rules are changed here.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import threading
from urllib.parse import urlsplit

_lock = threading.RLock()
_local = threading.local()
_stop_path = None
_journal_path = None


class ProviderStopped(RuntimeError):
    """Control signal: never convert an interrupted request into an answer."""


def configure(stop_path=None, journal_path=None):
    global _stop_path, _journal_path
    _stop_path = os.path.abspath(stop_path) if stop_path else None
    _journal_path = os.path.abspath(journal_path) if journal_path else None


def enabled():
    return _stop_path is not None


def fatal_reason(error):
    text = str(error).lower()
    billing = ("arrearage", "overdue-payment", "insufficient balance", "余额不足",
               "无可用资源包", "充值", "'1113'", '\"1113\"', "insufficient credits")
    auth = ("unauthorized", "invalid api key", "invalid_api_key", "authenticationerror")
    if any(word in text for word in billing):
        return "billing"
    if getattr(error, "status_code", None) in (401, 402):
        return "billing" if error.status_code == 402 else "authentication"
    if any(word in text for word in auth) or "error code: 401" in text:
        return "authentication"
    if "error code: 402" in text:
        return "billing"
    # A 429 / insufficient_quota alone is often TPM/RPM, not billing.
    return None


def check():
    if _stop_path and os.path.exists(_stop_path):
        raise ProviderStopped("Provider stop marker exists: " + _stop_path)


@contextmanager
def request_context(**fields):
    previous = getattr(_local, "context", {})
    _local.context = {**previous, **fields}
    try:
        yield
    finally:
        _local.context = previous


def record_request(status, model=None, provider=None, **fields):
    if not _journal_path:
        return
    provider_name = urlsplit(provider or "").hostname or str(provider or "unknown").split("/")[0]
    row = {"time_utc": datetime.now(timezone.utc).isoformat(),
           **getattr(_local, "context", {}), "status": status,
           "model": model, "provider": provider_name, **fields}
    with _lock:
        os.makedirs(os.path.dirname(_journal_path), exist_ok=True)
        with open(_journal_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()


def raise_if_stopped(error, model=None, provider=None):
    if isinstance(error, ProviderStopped):
        raise error
    reason = fatal_reason(error)
    if not _stop_path or not reason:
        return
    provider_name = urlsplit(provider or "").hostname or "unknown"
    row = {"time_utc": datetime.now(timezone.utc).isoformat(), "reason": reason,
           "model": model, "provider": provider_name,
           "status_code": getattr(error, "status_code", None),
           **getattr(_local, "context", {})}
    os.makedirs(os.path.dirname(_stop_path), exist_ok=True)
    # Exclusive creation means two workers cannot silently overwrite first cause.
    try:
        with open(_stop_path, "x", encoding="utf-8") as stream:
            json.dump(row, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
    except FileExistsError:
        pass
    record_request("fatal_" + reason, model=model, provider=provider,
                   status_code=getattr(error, "status_code", None))
    raise ProviderStopped("Provider " + reason + " failure; stopped via " + _stop_path) from error
