"""Errors whose message is safe and useful to show to the calling AI and to the user."""


class FactoryError(Exception):
    """Base class. The message must never contain an API key."""

    retryable = False


class ConfigError(FactoryError):
    """A key, program or setting is missing."""


class InputError(FactoryError):
    """The caller asked for something impossible or invalid."""


class BudgetError(FactoryError):
    """Going on would break a spending limit."""


class ProviderError(FactoryError):
    """An outside service failed."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None, unsent: bool = False):
        super().__init__(message)
        self.unsent = unsent  # the service certainly did not get the request, so nothing was charged
        self.retryable = retryable
        self.status = status


class ModerationError(ProviderError):
    """The outside service refused the content. Never reworded or retried automatically."""


class MediaError(FactoryError):
    """ffmpeg or a media file failed."""


class Cancelled(FactoryError):
    """The user cancelled the job."""
