"""Bounded, content-free process metrics. Metrics reset when the process restarts."""
import contextvars
import json
import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

request_id = contextvars.ContextVar("request_id", default="")
_lock = threading.Lock()
_samples = defaultdict(lambda: deque(maxlen=1000))
_counts = defaultdict(int)
logger = logging.getLogger("govassist.metrics")


@contextmanager
def measure(stage: str):
    started = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except Exception:
        outcome = "error"
        raise
    finally:
        duration = (time.perf_counter() - started) * 1000
        with _lock:
            _samples[stage].append(duration)
            _counts[f"{stage}.{outcome}"] += 1
        logger.info(json.dumps({"request_id": request_id.get(), "stage": stage,
                                "duration_ms": round(duration, 3), "outcome": outcome}))


def metrics_snapshot():
    with _lock:
        stages = {}
        for stage, values in _samples.items():
            ordered = sorted(values)
            stages[stage] = {"sample_count": len(ordered), "mean_ms": sum(ordered) / len(ordered),
                             "p50_ms": ordered[int((len(ordered) - 1) * .5)],
                             "p95_ms": ordered[int((len(ordered) - 1) * .95)]}
        return {"scope": "process; last 1000 durations per stage", "counts": dict(_counts), "stages": stages}
