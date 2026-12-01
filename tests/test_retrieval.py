"""Offline retrieval/data tests; external embedding/Qdrant integration is injected explicitly."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from govassist.rag.corpus import load_corpus, normalize_record, section_chunks
from govassist.rag.retrieval import BM25Retriever, SchemeRetriever, reciprocal_rank_fusion
from govassist.ingestion.quality import allowed_source_url, allowed_asset_url, merge_snapshot, persist_snapshot


def record(scheme_id="one", name="Farmer loan", description="Credit for farmers", **kwargs):
    return normalize_record(
        {
            "scheme_name": name,
            "description": description,
            "eligibility": "Age 18 to 60. Income below 100000.",
            "official_link": f"https://www.myscheme.gov.in/schemes/{scheme_id}",
            **kwargs,
        }
    )


class RetrievalTests(unittest.TestCase):
    def test_shipped_corpus_is_validated_without_changing_raw(self):
        source = Path("data/raw/scheme.json")
        before = source.read_bytes()
        records, findings = load_corpus(source)
        self.assertEqual(len(records), 46)
        self.assertEqual(sum(item["type"] == "invalid" for item in findings), 1)
        self.assertEqual(sum(item["type"] == "duplicate" for item in findings), 3)
        self.assertEqual(source.read_bytes(), before)

    def test_stable_ids_and_provenance(self):
        first = record()
        second = record(description="Updated content")
        self.assertEqual(first["scheme_id"], second["scheme_id"])
        self.assertNotEqual(first["content_hash"], second["content_hash"])
        self.assertEqual(first["provenance"]["source_url"], first["official_link"])
        self.assertIsNone(first["provenance"]["last_verified"])

    def test_metadata_changes_invalidate_hash_and_raw_json_does_not_nest(self):
        first = record()
        reviewed = normalize_record(
            {
                **first,
                "eligibility_rules": [{"field": "age", "operator": "gte", "value": 18}],
                "eligibility_rules_reviewed": True,
            }
        )
        self.assertNotEqual(first["content_hash"], reviewed["content_hash"])
        restored = normalize_record({**first, "raw_json": json.dumps(reviewed)})
        self.assertNotIn("raw_json", restored)
        self.assertTrue(restored["eligibility_rules_reviewed"])

    def test_bm25_exact_relevant_no_match_empty_and_duplicates(self):
        farmer = record()
        scholar = record("two", "Education scholarship", "University scholarships for students")
        retrieval = BM25Retriever([farmer, scholar, farmer])
        self.assertEqual(retrieval.search("farmer credit")[0]["scheme_id"], "one")
        self.assertEqual(retrieval.search("scholarships")[0]["scheme_id"], "two")
        self.assertEqual(retrieval.search("scholar")[0]["scheme_id"], "two")
        self.assertEqual(retrieval.search("quantum teleportation"), [])
        self.assertEqual(retrieval.search(""), [])
        self.assertEqual(retrieval.search("?!"), [])
        self.assertEqual(len(retrieval.records), 2)

    def test_profile_unknown_is_not_false(self):
        records = [record("one", state="Gujarat"), record("two", state="Kerala"), record("three")]
        ids = {r["scheme_id"] for r in BM25Retriever(records).search("farmer", profile={"state": "Gujarat"})}
        self.assertEqual(ids, {"one", "three"})

    def test_rrf_dedup_and_rank_based_scores(self):
        a, b, c = [record(scheme_id) for scheme_id in ("a", "b", "c")]
        fused = reciprocal_rank_fusion([[{**a, "score": 900}, b], [b, c]], constant=60)
        self.assertEqual(fused[0]["scheme_id"], "b")
        self.assertAlmostEqual(fused[0]["score"], 1 / 62 + 1 / 61)
        self.assertEqual(len(reciprocal_rank_fusion([[a, a]])), 1)

    def test_hybrid_combines_both_and_dense_failure_is_explicit(self):
        a, b = record("a"), record("b", "Student education", "University course")
        retriever = SchemeRetriever([a, b], dense_search=lambda query, k: [{**b, "score": 0.9}])
        payload = retriever.retrieve("farmer", mode="hybrid")
        self.assertEqual({r["scheme_id"] for r in payload["results"]}, {"a", "b"})
        self.assertFalse(payload["degraded"])

        def fails(query, k):
            raise TimeoutError("unreachable")

        retriever.dense_search = fails
        self.assertTrue(retriever.retrieve("farmer", mode="hybrid")["degraded"])
        with self.assertRaises(TimeoutError):
            retriever.retrieve("farmer", mode="hybrid", allow_fallback=False)

    def test_dense_threshold(self):
        r = record()
        retriever = SchemeRetriever([r], dense_search=lambda query, k: [{**r, "score": 0.1}])
        with patch.dict(os.environ, {"SIMILARITY_THRESHOLD": ".35"}):
            self.assertEqual(retriever.retrieve("farmer", mode="dense")["results"], [])

    def test_orphaned_and_stale_vectors_do_not_become_evidence(self):
        current = record("a")
        stale = {**current, "content_hash": "obsolete", "score": 0.9}
        orphan = {**record("not-in-corpus"), "score": 0.95}
        retriever = SchemeRetriever([current], dense_search=lambda query, k: [orphan, stale])
        self.assertEqual(retriever.retrieve("farmer", mode="dense")["results"], [])

    def test_unimplemented_reranker_is_explicit(self):
        with patch.dict(os.environ, {"RERANKING_ENABLED": "true"}):
            with self.assertRaisesRegex(ValueError, "not implemented"):
                SchemeRetriever([record()]).retrieve("farmer")

    def test_section_chunks_keep_identity_and_condition_boundaries(self):
        r = record(description="Long sentence. " * 160)
        first = section_chunks(r, max_chars=250)
        second = section_chunks(r, max_chars=250)
        self.assertEqual(first, second)
        self.assertEqual(len({chunk["id"] for chunk in first}), len(first))
        self.assertTrue(all(chunk["source"] == r["source"] for chunk in first))
        eligibility = [c for c in first if c["section"] == "eligibility"]
        self.assertEqual(len(eligibility), 1)
        self.assertIn("Income below 100000.", eligibility[0]["chunk_text"])

    def test_scraper_validation_and_non_destructive_atomic_merge(self):
        first = record()
        second = record("two")
        self.assertFalse(allowed_source_url("https://evil.test/schemes/x"))
        self.assertFalse(allowed_source_url("http://127.0.0.1/schemes/x"))
        self.assertFalse(allowed_source_url("https://www.myscheme.gov.in.evil.test/schemes/x"))
        self.assertTrue(allowed_source_url(first["official_link"]))
        self.assertTrue(allowed_asset_url("https://api.myscheme.gov.in/search"))
        self.assertFalse(allowed_asset_url("http://127.0.0.1/admin"))
        self.assertFalse(allowed_asset_url("https://myscheme.gov.in.evil.test/script.js"))
        self.assertEqual(len(merge_snapshot([first], [second])), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "schemes.json"
            persist_snapshot(path, [first])
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                persist_snapshot(path, [])
            self.assertEqual(path.read_bytes(), before)
            persist_snapshot(path, [second])
            self.assertEqual(len(json.loads(path.read_text())), 2)

    def test_database_preserves_rows_and_numeric_ids(self):
        from govassist.api import db_utils

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(db_utils, "DB_PATH", Path(tmp) / "schemes.db"),
            patch.dict(os.environ, {"SEED_SCHEMES": "false"}),
        ):
            db_utils.insert_schemes([record("a"), record("b")])
            original = db_utils.fetch_schemes_from_db()
            self.assertEqual(len(original), 2)  # same names different URLs preserved
            db_utils.upsert_scheme(record("a", description="New official content"))
            updated = db_utils.fetch_schemes_from_db()
            self.assertEqual([r["id"] for r in original], [r["id"] for r in updated])
            self.assertEqual(updated[0]["description"], "New official content")

    def test_partial_database_updates_preserve_source_and_invalidate_changed_rules(self):
        from govassist.api import db_utils

        rule = {
            "field": "age",
            "operator": "gte",
            "value": 18,
            "evidence": "Age 18 to 60.",
            "source": "https://www.myscheme.gov.in/schemes/partial",
        }
        original = record(
            "partial",
            benefits="Documented benefit",
            application_process="Apply at official office",
            documents_required=["Proof of residence"],
            eligibility_rules=[rule],
            eligibility_rules_reviewed=True,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(db_utils, "DB_PATH", Path(tmp) / "partial.db"),
            patch.dict(os.environ, {"SEED_SCHEMES": "false"}),
        ):
            db_utils.upsert_scheme(original)
            first = db_utils.fetch_schemes_from_db()[0]
            db_utils.upsert_scheme(
                {
                    "official_link": original["official_link"],
                    "scheme_name": "",
                    "description": "",
                    "benefits": "",
                    "eligibility": None,
                    "documents_required": [],
                    "application_process": "",
                }
            )
            unchanged = normalize_record(db_utils.fetch_schemes_from_db()[0])
            self.assertEqual(unchanged["id"], first["id"])
            self.assertEqual(unchanged["description"], original["description"])
            self.assertEqual(unchanged["benefits"], original["benefits"])
            self.assertEqual(unchanged["documents_required"], original["documents_required"])
            self.assertTrue(unchanged["eligibility_rules_reviewed"])
            self.assertEqual(unchanged["eligibility_rules"], [rule])
            from govassist.beneficiary import evaluate_scheme

            self.assertEqual(evaluate_scheme(unchanged, {"age": 30})["status"], "LIKELY_ELIGIBLE")
            db_utils.upsert_scheme(
                {"official_link": original["official_link"], "description": "Policy source updated", "benefits": ""}
            )
            changed = normalize_record(db_utils.fetch_schemes_from_db()[0])
            self.assertEqual(changed["description"], "Policy source updated")
            self.assertEqual(changed["benefits"], original["benefits"])
            self.assertEqual(changed["eligibility_rules"], [rule])
            self.assertFalse(changed["eligibility_rules_reviewed"])
            self.assertEqual(evaluate_scheme(changed, {"age": 30})["status"], "UNVERIFIED")
            self.assertEqual(changed["id"], first["id"])
            self.assertEqual(len(db_utils.fetch_schemes_from_db()), 1)
            db_utils.upsert_scheme(
                {"official_link": original["official_link"], "eligibility_rules": [{**rule, "value": 21}]}
            )
            unreviewed = normalize_record(db_utils.fetch_schemes_from_db()[0])
            self.assertFalse(unreviewed["eligibility_rules_reviewed"])
            self.assertEqual(unreviewed["eligibility_rules"][0]["value"], 21)

    def test_incremental_indexing_with_real_local_qdrant_and_injected_embeddings(self):
        try:
            from govassist.rag.vector_store import QdrantManager, _local_clients
        except ImportError:
            self.skipTest("qdrant-client not installed")
        from govassist.api import db_utils

        calls = []

        class TinyEmbedding:
            vector_size = 4

            def __init__(self, model_name):
                pass

            def embed_texts(self, texts):
                calls.append(len(texts))
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(db_utils, "DB_PATH", Path(tmp) / "schemes.db"),
            patch.dict(
                os.environ,
                {
                    "SEED_SCHEMES": "false",
                    "QDRANT_MODE": "local",
                    "QDRANT_LOCAL_PATH": str(Path(tmp) / "vectors"),
                    "QDRANT_COLLECTION": "test_sections",
                },
            ),
            patch("govassist.rag.embeddings.EmbeddingService", TinyEmbedding),
        ):
            db_utils.upsert_scheme(record("a"))
            db_utils.ingest_schemes_to_qdrant()
            manager = QdrantManager(collection_name="test_sections")
            count = manager.count()
            self.assertGreater(count, 1)
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as pool:
                searches = list(pool.map(lambda _: manager.search([1.0, 0.0, 0.0, 0.0]), range(4)))
            self.assertTrue(all(searches))

            self.assertEqual(len(calls), 1)
            db_utils.ingest_schemes_to_qdrant()
            self.assertEqual(len(calls), 1)
            db_utils.upsert_scheme(record("a", description="Updated credit evidence"))
            db_utils.ingest_schemes_to_qdrant()
            self.assertEqual(len(calls), 2)
            self.assertEqual(manager.count(), count)
            _local_clients.pop(str(Path(tmp) / "vectors")).close()


if __name__ == "__main__":
    unittest.main()
