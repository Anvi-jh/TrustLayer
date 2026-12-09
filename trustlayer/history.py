"""Persistent JSON store for previous TrustLayer analysis runs."""
import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

_LOCK = threading.Lock()
MAX_ENTRIES_PER_USER = 40


def _store_path():
    env_path = os.environ.get("TRUSTLAYER_HISTORY_PATH")
    if env_path:
        return Path(env_path)
    home_dir = Path.home() / ".trustlayer"
    try:
        home_dir.mkdir(parents=True, exist_ok=True)
        return home_dir / "history.json"
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "trustlayer"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback / "history.json"


def _read_all(path):
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_all(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def list_history(identity="default"):
    """Return lightweight metadata summaries of saved analyses (newest first)."""
    key = identity or "default"
    with _LOCK:
        store = _read_all(_store_path())
        items = store.get(key, [])
        return [
            {
                "id": item["id"],
                "created_at": item["created_at"],
                "kind": item["kind"],
                "dataset_name": item["dataset_name"],
                "title": item["title"],
                "headline": item["headline"],
            }
            for item in items
        ]


def get_history(identity, entry_id):
    """Fetch a single saved analysis entry including its full payload."""
    key = identity or "default"
    with _LOCK:
        store = _read_all(_store_path())
        for item in store.get(key, []):
            if item.get("id") == entry_id:
                return item
    return None


def save_history(identity, kind, dataset_name, title, headline, payload):
    """Persist an analysis snapshot and return its metadata dict."""
    key = identity or "default"
    entry = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": str(kind),
        "dataset_name": str(dataset_name or "Dataset"),
        "title": str(title),
        "headline": str(headline),
        "payload": payload,
    }
    with _LOCK:
        path = _store_path()
        store = _read_all(path)
        entries = store.get(key, [])
        entries.insert(0, entry)
        store[key] = entries[:MAX_ENTRIES_PER_USER]
        _write_all(path, store)
    return {k: v for k, v in entry.items() if k != "payload"}


def delete_history(identity, entry_id=None):
    """Delete one entry or clear all history for an identity."""
    key = identity or "default"
    with _LOCK:
        path = _store_path()
        store = _read_all(path)
        if entry_id is None:
            store[key] = []
        else:
            store[key] = [item for item in store.get(key, []) if item.get("id") != entry_id]
        _write_all(path, store)
    return True
