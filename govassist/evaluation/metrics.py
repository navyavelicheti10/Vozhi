"""Scheme-level ranked retrieval metrics; empty-label cases are scored separately."""

from __future__ import annotations
import math


def ranked_metrics(retrieved: list[str], relevant: list[str], k: int) -> dict[str, float]:
    if k <= 0:
        raise ValueError("K must be positive")
    labels = set(relevant)
    unique = list(dict.fromkeys(retrieved))[:k]
    hits = len(set(unique) & labels)
    return {"precision": hits / k, "recall": hits / len(labels) if labels else 0.0, "hit_rate": float(hits > 0)}


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    labels = set(relevant)
    for rank, scheme_id in enumerate(dict.fromkeys(retrieved), 1):
        if scheme_id in labels:
            return 1 / rank
    return 0.0


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    if not 0 <= quantile <= 1:
        raise ValueError("Quantile must be between 0 and 1")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(rows: list[dict], ks: tuple[int, ...] = (3, 5, 10)) -> dict:
    answerable = [row for row in rows if row["relevant_scheme_ids"]]
    negatives = [row for row in rows if not row["relevant_scheme_ids"]]
    report = {"queries": len(rows), "answerable_queries": len(answerable), "negative_queries": len(negatives)}
    for k in ks:
        for metric in ("precision", "recall", "hit_rate"):
            values = [
                ranked_metrics(row["retrieved_scheme_ids"], row["relevant_scheme_ids"], k)[metric] for row in answerable
            ]
            report[f"{metric}@{k}"] = sum(values) / len(values) if values else 0.0
    report["mrr@10"] = (
        sum(reciprocal_rank(row["retrieved_scheme_ids"][:10], row["relevant_scheme_ids"]) for row in answerable)
        / len(answerable)
        if answerable
        else 0.0
    )
    report["negative_abstention_rate"] = (
        sum(not row["retrieved_scheme_ids"] for row in negatives) / len(negatives) if negatives else None
    )
    latency = [row["latency_ms"] for row in rows]
    report.update(
        {
            "mean_latency_ms": sum(latency) / len(latency) if latency else 0.0,
            "p50_latency_ms": percentile(latency, 0.5),
            "p95_latency_ms": percentile(latency, 0.95),
        }
    )
    return report
