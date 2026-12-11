"""
Groq API Client
Wraps the Groq SDK with retry logic, error classification, and token tracking.
"""

import os
import time
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

try:
    from groq import Groq, APIConnectionError, APITimeoutError, RateLimitError, APIStatusError
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    logger.warning("groq package not installed. Run: pip install groq")


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MODEL       = "openai/gpt-oss-20b"    # fast, free-tier available on Groq
FALLBACK_MODEL      = "openai/gpt-oss-120b"   # higher quality fallback
MAX_RETRIES         = 3
RETRY_BACKOFF_BASE  = 2          # seconds (exponential: 2, 4, 8)
DEFAULT_TEMPERATURE = 0.2
# Increased from 1024 — the gpt-oss models use reasoning tokens internally,
# so a higher budget ensures the visible answer is never truncated.
DEFAULT_MAX_TOKENS  = 4096


class GroqClientError(Exception):
    """Raised when the Groq client encounters an unrecoverable error."""


class GroqClient:
    """
    Thread-safe Groq API client with:
    - Automatic retry on transient errors (connection, timeout, rate-limit)
    - Model fallback from gpt-oss-20b to gpt-oss-120b on quality failures
    - Token usage tracking across the session
    - Detailed error classification and logging
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        if not GROQ_AVAILABLE:
            raise RuntimeError(
                "groq package is not installed. Run: pip install groq"
            )

        self.api_key     = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise GroqClientError(
                "GROQ_API_KEY not found. Set it in your .env file or as an environment variable."
            )

        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens

        try:
            self.client = Groq(api_key=self.api_key)
        except Exception as e:
            raise GroqClientError(f"Failed to initialise Groq client: {e}") from e

        # Session-wide token counters
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_requests          = 0
        self.total_errors            = 0

    # ── Core chat completion ─────────────────────────────────────────────────

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Send a chat completion request to Groq.

        Args:
            messages:      List of {"role": "user"|"assistant", "content": "..."}.
            model:         Override the default model for this call.
            temperature:   Override temperature.
            max_tokens:    Override max_tokens.
            system_prompt: If provided, prepend as the system message.

        Returns:
            The assistant's reply as a plain string.

        Raises:
            GroqClientError: On unrecoverable API errors.
        """
        if not messages:
            raise ValueError("messages list cannot be empty.")

        _model       = model       or self.model
        _temperature = temperature if temperature is not None else self.temperature
        _max_tokens  = max_tokens  or self.max_tokens

        # Build full message list
        full_messages: List[Dict[str, str]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=_model,
                    messages=full_messages,
                    temperature=_temperature,
                    max_tokens=_max_tokens,
                )
                # Track tokens
                usage = response.usage
                if usage:
                    self.total_prompt_tokens     += usage.prompt_tokens
                    self.total_completion_tokens += usage.completion_tokens
                self.total_requests += 1

                choice  = response.choices[0]
                content = choice.message.content

                # Handle finish_reason="length" — response was cut off
                if choice.finish_reason == "length":
                    logger.warning(
                        "Response was truncated (finish_reason=length). "
                        "Consider increasing max_tokens or reducing prompt size."
                    )

                # gpt-oss models may return empty content on very long prompts;
                # retry once with the fallback model before giving up.
                if not content or not content.strip():
                    if _model != FALLBACK_MODEL and attempt == 1:
                        logger.warning(
                            "Empty content from %s — retrying with fallback model %s",
                            _model, FALLBACK_MODEL,
                        )
                        _model = FALLBACK_MODEL
                        continue
                    raise GroqClientError(
                        f"Groq returned an empty response (model={_model}, "
                        f"finish_reason={choice.finish_reason})."
                    )

                return content.strip()

            except RateLimitError as e:
                wait = RETRY_BACKOFF_BASE ** attempt
                logger.warning(f"Rate limit hit (attempt {attempt}/{MAX_RETRIES}). Retrying in {wait}s ...")
                last_error = e
                time.sleep(wait)

            except APITimeoutError as e:
                wait = RETRY_BACKOFF_BASE ** attempt
                logger.warning(f"API timeout (attempt {attempt}/{MAX_RETRIES}). Retrying in {wait}s ...")
                last_error = e
                time.sleep(wait)

            except APIConnectionError as e:
                wait = RETRY_BACKOFF_BASE ** attempt
                logger.warning(f"Connection error (attempt {attempt}/{MAX_RETRIES}). Retrying in {wait}s ...")
                last_error = e
                time.sleep(wait)

            except APIStatusError as e:
                # tool_use_failed (400) happens when gpt-oss tries to call a tool
                # despite no tools being registered.  Retry once with an explicit
                # "no tool calls" reminder injected into the messages.
                if e.status_code == 400 and "tool_use_failed" in str(e.message):
                    if attempt < MAX_RETRIES:
                        logger.warning(
                            "tool_use_failed on attempt %d — injecting plain-text reminder and retrying.",
                            attempt,
                        )
                        # Prepend a strong anti-tool-call instruction
                        reminder = {
                            "role": "system",
                            "content": (
                                "IMPORTANT: You must NOT use function calls or tool calls. "
                                "Output plain text only."
                            ),
                        }
                        if full_messages and full_messages[0]["role"] == "system":
                            full_messages[0]["content"] = (
                                reminder["content"] + "\n\n" + full_messages[0]["content"]
                            )
                        else:
                            full_messages.insert(0, reminder)
                        last_error = e
                        time.sleep(1)
                        continue
                # All other 4xx errors are not retryable
                self.total_errors += 1
                raise GroqClientError(
                    f"Groq API error {e.status_code}: {e.message}"
                ) from e

            except GroqClientError:
                # Re-raise our own errors without wrapping
                raise

            except Exception as e:
                self.total_errors += 1
                raise GroqClientError(f"Unexpected error calling Groq API: {e}") from e

        self.total_errors += 1
        raise GroqClientError(
            f"Groq API request failed after {MAX_RETRIES} retries. Last error: {last_error}"
        )

    # ── Convenience helpers ──────────────────────────────────────────────────

    def simple_query(self, user_message: str, system_prompt: str = "") -> str:
        """Single-turn query shorthand."""
        messages = [{"role": "user", "content": user_message}]
        return self.chat(messages, system_prompt=system_prompt or None)

    def get_usage_stats(self) -> Dict[str, int]:
        return {
            "total_requests":          self.total_requests,
            "total_prompt_tokens":     self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens":            self.total_prompt_tokens + self.total_completion_tokens,
            "total_errors":            self.total_errors,
        }
