import asyncio

from govassist.api.db_utils import refresh_indexes_from_db
from govassist.config import get_settings
from govassist.ingestion.scraper import main


if __name__ == "__main__":
    asyncio.run(main())
    if get_settings().auto_ingest:
        refreshed = refresh_indexes_from_db()
        print(
            "Post-scrape index refresh complete. "
            f"Qdrant={refreshed['qdrant_count']} Graph={refreshed['graph_count']}"
        )
