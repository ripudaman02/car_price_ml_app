import traceback

class AppException(Exception):
    """Custom exception that preserves original stack trace and message."""
    def __init__(self, message: str, errors: Exception | None = None):
        if errors:
            message = f"{message}\nCaused by: {errors}\nTraceback:\n{traceback.format_exc()}"
        super().__init__(message)
        self.original = errors
