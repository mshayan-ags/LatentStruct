"""
log_to_mongo.py - record finished training runs in MongoDB.

    from log_to_mongo import log_training_run
    log_training_run("sdxl-flyer-lora", "captions_new_v2.json", {"loss": 0.12, "steps": 5600})

Configuration (environment variables, never hardcode credentials):
  MONGO_URI          default "mongodb://localhost:27017"
  MONGO_DB           default "ml_training"
  MONGO_COLLECTION   default "training_runs"
  MONGO_DISABLE=1    skip logging entirely (e.g. on a laptop without a database)

Logging is best-effort: if MongoDB or pymongo is unavailable, a warning is printed
and None is returned. A logging problem must never crash or discard a training run.
A copy of every record is also appended to runs_log.jsonl as a local fallback.
"""
import getpass
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone

LOCAL_FALLBACK_FILE = os.environ.get("RUN_LOG_FALLBACK", "runs_log.jsonl")


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count()}
    except Exception:
        pass
    return {"gpu": None, "gpu_count": 0}


def _jsonable(obj):
    """Make numpy / torch scalars and other odd types BSON/JSON friendly."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):  # numpy / torch scalar
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _write_local(record):
    try:
        with open(LOCAL_FALLBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception as e:
        print(f"[log_to_mongo] could not write {LOCAL_FALLBACK_FILE}: {e}")


def log_training_run(model_name, dataset_name, metrics, extra=None):
    """
    Insert one training-run record. Returns the inserted id (str) or None.

    model_name   - e.g. "sdxl-flyer-lora"
    dataset_name - e.g. os.path.basename(captions_file)
    metrics      - dict, e.g. {"loss": 0.12, "steps": 5600}
    extra        - optional dict of additional fields (config, hyper-parameters, ...)
    """
    record = {
        "model": model_name,
        "dataset": dataset_name,
        "metrics": _jsonable(metrics or {}),
        "created_at": datetime.now(timezone.utc),
        "host": socket.gethostname(),
        "user": getpass.getuser() if hasattr(getpass, "getuser") else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_commit": _git_commit(),
        **_gpu_info(),
    }
    if extra:
        record["extra"] = _jsonable(extra)

    # Local copy first - survives even if the database is down.
    _write_local({**record, "created_at": record["created_at"].isoformat()})

    if os.environ.get("MONGO_DISABLE", "").lower() in ("1", "true", "yes"):
        return None

    try:
        from pymongo import MongoClient
    except ImportError:
        print("[log_to_mongo] pymongo not installed (pip install pymongo); "
              f"run saved to {LOCAL_FALLBACK_FILE} only.")
        return None

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    db_name = os.environ.get("MONGO_DB", "ml_training")
    coll_name = os.environ.get("MONGO_COLLECTION", "training_runs")
    client = None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=3000, connectTimeoutMS=3000)
        result = client[db_name][coll_name].insert_one(record)
        print(f"[log_to_mongo] logged run {result.inserted_id} to {db_name}.{coll_name}")
        return str(result.inserted_id)
    except Exception as e:
        print(f"[log_to_mongo] MongoDB unavailable ({type(e).__name__}); "
              f"run saved to {LOCAL_FALLBACK_FILE} only.")
        return None
    finally:
        if client is not None:
            client.close()
