"""Explicit corpus seed and incremental indexing: python -m govassist.ingestion.index."""

import argparse
from govassist.api.db_utils import fetch_schemes_from_db, ingest_schemes_to_qdrant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument(
        "--rebuild", action="store_true", help="Explicitly destroy and rebuild the configured vector collection"
    )
    args = parser.parse_args()
    count = len(fetch_schemes_from_db())
    print(f"SQLite schemes: {count}")
    if not args.seed_only:
        print(f"Indexed schemes: {ingest_schemes_to_qdrant(force_recreate=args.rebuild)}")


if __name__ == "__main__":
    main()
