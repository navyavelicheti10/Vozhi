import uvicorn

from govassist.api.app import app as app
from govassist.config import get_settings


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "govassist.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )
