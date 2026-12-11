"""
Centralised Error Handling Utilities
Provides structured error types, a decorator for safe agent execution,
and a user-friendly error formatter for the CLI.
"""

import logging
import traceback
import functools
from typing import Callable, Any, TypeVar, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# ─────────────────────────────────────────────────────────────────────────────
# Custom Exception Hierarchy
# ─────────────────────────────────────────────────────────────────────────────

class SupplyChainAgentError(Exception):
    """Base exception for all supply chain agent errors."""


class ConfigurationError(SupplyChainAgentError):
    """Raised when required config (API keys, env vars) is missing or invalid."""


class RAGInitError(SupplyChainAgentError):
    """Raised when the RAG pipeline fails to initialise."""


class AgentExecutionError(SupplyChainAgentError):
    """Raised when an agent fails to produce a response."""


class DatasetError(SupplyChainAgentError):
    """Raised when the mock dataset is malformed or unavailable."""


# ─────────────────────────────────────────────────────────────────────────────
# Error Info Dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ErrorInfo:
    error_type:  str
    message:     str
    suggestion:  str
    recoverable: bool
    detail:      Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# Error Classifier
# ─────────────────────────────────────────────────────────────────────────────

def classify_error(exc: Exception) -> ErrorInfo:
    """Convert any exception into a structured ErrorInfo with user-friendly guidance."""

    msg = str(exc).lower()

    if "groq_api_key" in msg or "api key" in msg or "authentication" in msg:
        return ErrorInfo(
            error_type="Authentication Error",
            message="GROQ API key is missing or invalid.",
            suggestion=(
                "1. Copy .env.example to .env\n"
                "2. Add your key: GROQ_API_KEY=gsk_...\n"
                "3. Get a free key at https://console.groq.com"
            ),
            recoverable=False,
            detail=str(exc),
        )

    if "rate limit" in msg or "ratelimit" in msg or "429" in msg:
        return ErrorInfo(
            error_type="Rate Limit Error",
            message="Groq API rate limit reached.",
            suggestion="Wait 30–60 seconds and retry. Consider upgrading your Groq plan.",
            recoverable=True,
            detail=str(exc),
        )

    if "connection" in msg or "timeout" in msg or "network" in msg:
        return ErrorInfo(
            error_type="Network Error",
            message="Could not reach the Groq API.",
            suggestion="Check your internet connection and try again.",
            recoverable=True,
            detail=str(exc),
        )

    if "sentence_transformers" in msg or "sentence-transformers" in msg:
        return ErrorInfo(
            error_type="Missing Dependency",
            message="sentence-transformers is not installed.",
            suggestion="Run: pip install sentence-transformers",
            recoverable=False,
            detail=str(exc),
        )

    if "faiss" in msg:
        return ErrorInfo(
            error_type="Missing Dependency",
            message="faiss-cpu is not installed.",
            suggestion="Run: pip install faiss-cpu",
            recoverable=False,
            detail=str(exc),
        )

    if "groq" in msg and "install" in msg:
        return ErrorInfo(
            error_type="Missing Dependency",
            message="groq package is not installed.",
            suggestion="Run: pip install groq",
            recoverable=False,
            detail=str(exc),
        )

    if "index not built" in msg or "rag pipeline not" in msg:
        return ErrorInfo(
            error_type="RAG Not Ready",
            message="The RAG vector index has not been built yet.",
            suggestion="The system should build it automatically on first run. If this persists, delete the vector_store/ folder and restart.",
            recoverable=True,
            detail=str(exc),
        )

    if isinstance(exc, ConfigurationError):
        return ErrorInfo(
            error_type="Configuration Error",
            message=str(exc),
            suggestion="Check your .env file and ensure all required variables are set.",
            recoverable=False,
        )

    if isinstance(exc, DatasetError):
        return ErrorInfo(
            error_type="Dataset Error",
            message=str(exc),
            suggestion="The mock dataset may be corrupted. Check data/mock_data.py.",
            recoverable=False,
        )

    # Generic fallback
    return ErrorInfo(
        error_type=type(exc).__name__,
        message=str(exc) or "An unexpected error occurred.",
        suggestion="Check the logs for more details. Try restarting the application.",
        recoverable=True,
        detail=traceback.format_exc(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Safe-execution Decorator
# ─────────────────────────────────────────────────────────────────────────────

def safe_execute(default_return: Any = None, log_tb: bool = True):
    """
    Decorator: catches all exceptions from a function, logs them,
    and returns `default_return` instead of crashing.

    Usage:
        @safe_execute(default_return="Error occurred.")
        def my_func(): ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if log_tb:
                    logger.error(
                        "Error in %s: %s\n%s",
                        func.__name__, e, traceback.format_exc()
                    )
                else:
                    logger.error("Error in %s: %s", func.__name__, e)
                return default_return
        return wrapper  # type: ignore
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Startup Validator
# ─────────────────────────────────────────────────────────────────────────────

def validate_environment() -> list[str]:
    """
    Check all required dependencies and environment variables.
    Returns a list of error strings (empty = all good).
    """
    import os
    errors = []

    # Check API key
    if not os.getenv("GROQ_API_KEY"):
        errors.append(
            "GROQ_API_KEY not set. Copy .env.example → .env and add your key."
        )

    # Check packages
    try:
        import groq  # noqa: F401
    except ImportError:
        errors.append("groq not installed → pip install groq")

    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        errors.append("sentence-transformers not installed → pip install sentence-transformers")

    try:
        import faiss  # noqa: F401
    except ImportError:
        errors.append("faiss-cpu not installed → pip install faiss-cpu")

    try:
        import numpy  # noqa: F401
    except ImportError:
        errors.append("numpy not installed → pip install numpy")

    return errors
