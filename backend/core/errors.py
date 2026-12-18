"""Stable, public error codes for API responses.

Services must never put raw exception text (file paths, model-cache
locations, library internals) into a response body. Instead they return
one of these codes plus its fixed message, and log the full exception
server-side with ``logger.exception``.
"""

from __future__ import annotations

import logging
from enum import Enum


class ErrorCode(str, Enum):
    OCR_ENGINE_UNAVAILABLE = "OCR_ENGINE_UNAVAILABLE"
    FACE_DETECTOR_UNAVAILABLE = "FACE_DETECTOR_UNAVAILABLE"
    DEEPFAKE_MODEL_UNAVAILABLE = "DEEPFAKE_MODEL_UNAVAILABLE"
    IDENTITY_MODEL_UNAVAILABLE = "IDENTITY_MODEL_UNAVAILABLE"
    FORENSICS_MODEL_UNAVAILABLE = "FORENSICS_MODEL_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


PUBLIC_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.OCR_ENGINE_UNAVAILABLE: (
        "OCR engine could not process the image."
    ),
    ErrorCode.FACE_DETECTOR_UNAVAILABLE: (
        "Face detection is unavailable right now."
    ),
    ErrorCode.DEEPFAKE_MODEL_UNAVAILABLE: (
        "Face was detected but the deepfake checkpoint could not be "
        "loaded or executed."
    ),
    ErrorCode.IDENTITY_MODEL_UNAVAILABLE: (
        "Verification model could not be loaded."
    ),
    ErrorCode.FORENSICS_MODEL_UNAVAILABLE: (
        "Deepfake checkpoint could not be loaded; no model prediction "
        "was produced."
    ),
    ErrorCode.INTERNAL_ERROR: "Something went wrong on the server.",
}


def public_message(code: ErrorCode) -> str:
    """The one fixed client-facing message for ``code``."""
    return PUBLIC_MESSAGES[code]


def log_failure(logger: logging.Logger, code: ErrorCode, context: str) -> None:
    """Log the active exception with its traceback, server-side only.

    Call from inside an ``except`` block. The exception text goes to the
    log; the response only ever carries ``code`` and its fixed message.
    """
    logger.exception("%s (%s)", context, code.value)
