"""Run `python -m govassist.evaluation.run_retrieval_eval --modes keyword dense hybrid`."""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from govassist.evaluation.metrics import summarize, reciprocal_rank
from govassist.rag.corpus import PROJECT_ROOT, load_corpus
from govassist.rag.retrieval import SchemeRetriever
from govassist.config import get_settings


def load_dataset(path: Path, valid_ids: set[str], records: dict | None = None) -> dict:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or not isinstance(dataset.get("version"), str) or not dataset["version"].strip():
        raise ValueError("Evaluation dataset requires a nonempty version")
    if not isinstance(dataset.get("examples"), list) or not dataset["examples"]:
        raise ValueError("Evaluation dataset requires a nonempty examples array")
    if not isinstance(dataset.get("limitations"), list) or not all(
        isinstance(item, str) for item in dataset["limitations"]
    ):
        raise ValueError("Evaluation dataset limitations must be an array of strings")
    seen_ids, seen_queries = set(), set()
    for example in dataset["examples"]:
        if not isinstance(example, dict):
            raise ValueError("Each evaluation example must be an object")
        for field in ("query_id", "query", "language", "category", "expected_retrieval_behavior"):
            if not isinstance(example.get(field), str) or not example[field].strip():
                raise ValueError(f"Evaluation example requires nonempty {field}")
        if not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", example["language"]):
            raise ValueError(f"Invalid evaluation language tag: {example['query_id']}")
        labels = example.get("relevant_scheme_ids")
        if (
            not isinstance(labels, list)
            or not all(isinstance(label, str) and label for label in labels)
            or len(labels) != len(set(labels))
        ):
            raise ValueError(f"Relevant scheme IDs must be unique strings: {example['query_id']}")
        behavior = example["expected_retrieval_behavior"]
        if behavior not in {"retrieve", "clarify", "abstain"}:
            raise ValueError(f"Invalid expected retrieval behavior: {example['query_id']}")
        if (behavior == "retrieve") != bool(labels):
            raise ValueError(f"Expected behavior conflicts with relevance labels: {example['query_id']}")
        if example["query_id"] in seen_ids or example["query"].casefold().strip() in seen_queries:
            raise ValueError("Duplicate evaluation query or ID")
        if not set(example["relevant_scheme_ids"]) <= valid_ids:
            raise ValueError(f"Unknown scheme labels: {example['query_id']}")
        if example["relevant_scheme_ids"] and not example.get("label_evidence"):
            raise ValueError(f"Missing label evidence: {example['query_id']}")
        if records:
            for scheme_id in example["relevant_scheme_ids"]:
                if example["label_evidence"].casefold() not in records[scheme_id]["search_text"].casefold():
                    raise ValueError(f"Label evidence absent from source: {example['query_id']}")
                if example.get("source_url") != records[scheme_id]["official_link"]:
                    raise ValueError(f"Label source URL mismatch: {example['query_id']}")
        seen_ids.add(example["query_id"])
        seen_queries.add(example["query"].casefold().strip())
    return dataset


def evaluate(retriever: SchemeRetriever, examples: list[dict], mode: str) -> dict:
    warmup_started = time.perf_counter()
    retriever.retrieve("retrieval warmup", mode=mode, top_k=10, allow_fallback=False)
    warmup_ms = (time.perf_counter() - warmup_started) * 1000
    rows = []
    for example in examples:
        started = time.perf_counter()
        # No fallback: a hybrid failure cannot masquerade as a hybrid benchmark.
        payload = retriever.retrieve(example["query"], mode=mode, top_k=10, allow_fallback=False)
        rows.append(
            {
                **example,
                "retrieved_scheme_ids": [record["scheme_id"] for record in payload["results"]],
                "latency_ms": (time.perf_counter() - started) * 1000,
            }
        )
    languages = {
        language: summarize([row for row in rows if row["language"] == language])
        for language in sorted({row["language"] for row in rows})
    }
    failures = [
        row
        for row in rows
        if (row["relevant_scheme_ids"] and not set(row["retrieved_scheme_ids"][:3]) & set(row["relevant_scheme_ids"]))
        or (not row["relevant_scheme_ids"] and row["retrieved_scheme_ids"])
    ]
    return {
        "status": "completed",
        "warmup_ms": warmup_ms,
        "metrics": summarize(rows),
        "by_language": languages,
        "by_category": {
            category: summarize([row for row in rows if row["category"] == category])
            for category in sorted({row["category"] for row in rows})
        },
        "failures": failures,
        "queries": rows,
    }


class LegacyDenseBaseline:
    """Original active embedding text format, evaluated on the same validated corpus."""

    def __init__(self, records):
        import numpy as np
        from govassist.rag.embeddings import EmbeddingService

        started = time.perf_counter()
        self.records = records
        self.embedding = EmbeddingService(get_settings().embedding_model)
        texts = []
        for record in records:
            texts.append(
                f"Scheme: {record.get('scheme_name', '')}\nCategory: {record.get('category', '')}\n\n"
                f"Description: {record.get('description', '')[:500]}\n\n"
                f"Benefits:\n{record.get('benefits', '')[:500]}\n\n"
                f"Eligibility:\n{record.get('eligibility', '')[:500]}\n\n"
                f"Documents Required:\n{record.get('documents_required', '')}\n\n"
                f"Application Process:\n{record.get('application_process', '')[:300]}"
            )
        self.vectors = np.asarray(self.embedding.embed_texts(texts))
        self.build_ms = (time.perf_counter() - started) * 1000

    def search(self, query, top_k):
        import numpy as np

        scores = self.vectors @ np.asarray(self.embedding.embed_query(query))
        ranking = np.argsort(-scores)[:top_k]
        return [{**self.records[int(index)], "score": float(scores[index])} for index in ranking]


def dependency_versions():
    versions = {}
    for package in (
        "torch",
        "sentence-transformers",
        "transformers",
        "qdrant-client",
        "numpy",
        "scipy",
        "scikit-learn",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("retrieval_v1.json"))
    parser.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data/raw/scheme.json")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("keyword", "dense-baseline", "dense", "hybrid"),
        default=["keyword", "dense-baseline", "dense", "hybrid"],
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "govassist/evaluation/results")
    args = parser.parse_args()
    # Evaluation must never trigger surprise model downloads.
    os.environ.setdefault("EMBEDDING_LOCAL_FILES_ONLY", "true")
    records, findings = load_corpus(args.corpus)
    dataset = load_dataset(
        args.dataset, {record["scheme_id"] for record in records}, {record["scheme_id"]: record for record in records}
    )
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset["version"],
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "corpus_records": len(records),
        "corpus_findings": findings,
        "configuration": {
            "embedding_model": get_settings().embedding_model,
            "vector_dimensions": 384 if get_settings().embedding_model == "BAAI/bge-small-en-v1.5" else None,
            "normalization": "L2",
            "distance": "cosine",
            "dense_threshold": get_settings().similarity_threshold,
            "bm25_k1": get_settings().bm25_k1,
            "bm25_b": get_settings().bm25_b,
            "rrf_constant": get_settings().rrf_k,
            "top_k": 10,
            "chunking": "section-v1 target1600 chars; clauses preserved",
            "reranker": None,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": dependency_versions(),
            "omp_threads": os.getenv("OMP_NUM_THREADS"),
            "mkl_threads": os.getenv("MKL_NUM_THREADS"),
        },
        "limitations": dataset["limitations"],
        "experiments": {},
    }
    for mode in args.modes:
        try:
            if mode == "dense-baseline":
                baseline = LegacyDenseBaseline(records)
                retriever = SchemeRetriever(records, dense_search=baseline.search, dense_threshold=-1)
                experiment = evaluate(retriever, dataset["examples"], "dense")
                experiment["configuration"] = {
                    "chunking": "legacy whole scheme; description/benefits/eligibility truncated500 chars, application300",
                    "similarity_threshold": None,
                    "search": "exact cosine over normalized vectors",
                    "index_build_ms": baseline.build_ms,
                }
            else:
                retriever = SchemeRetriever(records)
                experiment = evaluate(retriever, dataset["examples"], mode)
            report["experiments"][mode] = experiment
        except Exception as exc:
            report["experiments"][mode] = {
                "status": "unavailable",
                "reason": type(exc).__name__,
                "detail": "Dense model/vector collection unavailable or incompatible; no fallback metrics reported.",
            }
        print(mode, report["experiments"][mode].get("metrics", report["experiments"][mode]["status"]))
    available = {
        name: experiment for name, experiment in report["experiments"].items() if experiment["status"] == "completed"
    }
    report["comparisons"] = {}
    for left, left_result in available.items():
        for right, right_result in available.items():
            if left >= right:
                continue
            wins, losses, ties = [], [], 0
            for a, b in zip(left_result["queries"], right_result["queries"]):
                if not a["relevant_scheme_ids"]:
                    continue
                delta = reciprocal_rank(a["retrieved_scheme_ids"], a["relevant_scheme_ids"]) - reciprocal_rank(
                    b["retrieved_scheme_ids"], b["relevant_scheme_ids"]
                )
                if delta > 0:
                    wins.append({"query_id": a["query_id"], "category": a["category"], "language": a["language"]})
                elif delta < 0:
                    losses.append({"query_id": a["query_id"], "category": a["category"], "language": a["language"]})
                else:
                    ties += 1
            report["comparisons"][f"{left}_vs_{right}"] = {"left_better": wins, "right_better": losses, "ties": ties}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "retrieval_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metric_rows = [
        {"retriever": mode, **experiment["metrics"]}
        for mode, experiment in report["experiments"].items()
        if "metrics" in experiment
    ]
    if metric_rows:
        with (args.output_dir / "retrieval_metrics.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(metric_rows[0]))
            writer.writeheader()
            writer.writerows(metric_rows)
    lines = [
        "# Retrieval experiment",
        "",
        f"Dataset: {report['dataset_version']}; valid source records: {len(records)}; queries: {len(dataset['examples'])}.",
        "",
        "| Retriever | Recall@3 | Recall@5 | Recall@10 | Precision@5 | MRR@10 | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, experiment in report["experiments"].items():
        if "metrics" not in experiment:
            lines.append(f"| {mode} | unavailable | | | | | | |")
            continue
        metrics = experiment["metrics"]
        values = [
            metrics[key]
            for key in (
                "recall@3",
                "recall@5",
                "recall@10",
                "precision@5",
                "mrr@10",
                "p50_latency_ms",
                "p95_latency_ms",
            )
        ]
        lines.append("| " + mode + " | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            *[f"- {limitation}" for limitation in dataset["limitations"]],
            "",
            "Failures and per-language measurements are recorded in retrieval_results.json. No dense/hybrid numbers are reported when their dependencies or index are unavailable.",
            "",
        ]
    )
    (args.output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return int(any(experiment["status"] != "completed" for experiment in report["experiments"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
