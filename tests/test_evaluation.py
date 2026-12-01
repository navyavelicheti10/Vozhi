"""Known-answer metric validation and strict experiment-label validation."""

import copy
from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from govassist.evaluation.metrics import percentile, ranked_metrics, reciprocal_rank, summarize
from govassist.evaluation.run_retrieval_eval import evaluate, load_dataset, main
from govassist.rag.corpus import load_corpus
from govassist.rag.retrieval import SchemeRetriever


class EvaluationTests(unittest.TestCase):
    def test_known_metric_formulas(self):
        self.assertEqual(
            ranked_metrics(["a", "b", "c"], ["b", "d"], 3), {"precision": 1 / 3, "recall": 0.5, "hit_rate": 1.0}
        )
        self.assertEqual(reciprocal_rank(["a", "b"], ["b"]), 0.5)
        self.assertEqual(reciprocal_rank(["a"], ["b"]), 0)
        self.assertEqual(ranked_metrics(["a", "a"], ["a"], 3)["precision"], 1 / 3)
        self.assertEqual(percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5], 0.95), 4.8)

    def test_negatives_are_separate_and_latency_is_measured(self):
        report = summarize(
            [
                {"retrieved_scheme_ids": ["a"], "relevant_scheme_ids": ["a"], "latency_ms": 2},
                {"retrieved_scheme_ids": [], "relevant_scheme_ids": [], "latency_ms": 4},
            ]
        )
        self.assertEqual(report["recall@3"], 1)
        self.assertEqual(report["negative_abstention_rate"], 1)
        self.assertEqual(report["mean_latency_ms"], 3)

    def test_dataset_ids_verified_against_source_and_keywords_run(self):
        records, _ = load_corpus()
        ids = {r["scheme_id"] for r in records}
        dataset = load_dataset(
            Path("govassist/evaluation/retrieval_v1.json"), ids, {r["scheme_id"]: r for r in records}
        )
        self.assertGreaterEqual(len(dataset["examples"]), 50)
        result = evaluate(SchemeRetriever(records), dataset["examples"], "keyword")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["queries"]), len(dataset["examples"]))
        self.assertGreater(result["metrics"]["mean_latency_ms"], 0)

    def test_dataset_schema_rejects_invalid_language_behavior_and_missing_fields(self):
        template = json.loads(Path("govassist/evaluation/retrieval_v1.json").read_text())
        template["examples"] = template["examples"][:1]
        records, _ = load_corpus()
        ids = {record["scheme_id"] for record in records}
        for field, value in (
            ("language", "English"),
            ("expected_retrieval_behavior", "pretend"),
            ("expected_retrieval_behavior", "abstain"),
            ("category", None),
            ("relevant_scheme_ids", "pmsby"),
        ):
            dataset = copy.deepcopy(template)
            dataset["examples"][0][field] = value
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.json"
                path.write_text(json.dumps(dataset))
                with self.assertRaises(ValueError):
                    load_dataset(path, ids)

    def test_requested_unavailable_experiment_writes_report_and_returns_failure(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sys.argv", ["eval", "--modes", "dense", "--output-dir", tmp]),
            patch("govassist.evaluation.run_retrieval_eval.evaluate", side_effect=TimeoutError("offline")),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(), 1)
            report = json.loads((Path(tmp) / "retrieval_results.json").read_text())
            self.assertEqual(report["experiments"]["dense"]["status"], "unavailable")
            self.assertNotIn("metrics", report["experiments"]["dense"])

    def test_experiment_never_reports_fallback_as_dense(self):
        def fails(query, k):
            raise TimeoutError("missing vector service")

        retriever = SchemeRetriever([], dense_search=fails)
        with self.assertRaises(TimeoutError):
            evaluate(
                retriever,
                [{"query_id": "x", "query": "farmer", "language": "en", "relevant_scheme_ids": ["x"]}],
                "dense",
            )


if __name__ == "__main__":
    unittest.main()
