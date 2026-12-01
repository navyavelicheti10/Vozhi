"""Safe domain errors; messages may be returned to API clients."""


class ServiceError(RuntimeError):
    def __init__(self, category: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.category = category
        self.message = message
        self.status_code = status_code
