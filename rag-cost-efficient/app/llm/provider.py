"""
LLM provider abstractions for the RAG application.

Supports Google Gemini (via ``google-generativeai``) and OpenAI
(via ``openai``).  Each provider implements the same ``generate``
interface so the rest of the system is backend-agnostic.
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config.settings import Settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response data class
# ---------------------------------------------------------------------------


@dataclass
class LLMResponse:
    """Structured response from an LLM generation call.

    Attributes:
        text: The generated text.
        tokens_used: Number of tokens consumed (input + output).
        generation_time_ms: Wall-clock generation time in milliseconds.
        model: The model identifier that produced this response.
    """

    text: str
    tokens_used: int
    generation_time_ms: float
    model: str


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLLMProvider(ABC):
    """Abstract base for LLM providers.

    Subclasses must implement ``generate`` which takes a prompt string
    and returns an ``LLMResponse``.
    """

    @abstractmethod
    def generate(self, prompt: str) -> LLMResponse:
        """Generate a response for the given prompt.

        Args:
            prompt: The full prompt to send to the LLM.

        Returns:
            An ``LLMResponse`` with the generated text and metadata.

        Raises:
            RuntimeError: If the API call fails.
        """


# ---------------------------------------------------------------------------
# Gemini provider
# ---------------------------------------------------------------------------


class GeminiProvider(BaseLLMProvider):
    """LLM provider using the Google Gemini API.

    Uses the modern ``google.genai`` SDK directly (not LangChain).

    Args:
        settings: Application settings with API key and model name.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialise the Gemini client.

        Args:
            settings: Application settings.

        Raises:
            ValueError: If ``GEMINI_API_KEY`` is not set.
            ImportError: If ``google-genai`` is not installed.
        """
        if not settings.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY must be set when using the Gemini provider. "
                "Set it in your .env file or as an environment variable."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for the Gemini provider. "
                "Install with: pip install google-genai"
            ) from exc

        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self._types = types
        self._model_name = settings.GEMINI_MODEL
        self._temperature = settings.TEMPERATURE
        self._max_tokens = settings.MAX_TOKENS
        logger.info("GeminiProvider initialised (model=%s)", self._model_name)

    def generate(self, prompt: str) -> LLMResponse:
        """Generate a response using Gemini.

        Args:
            prompt: The full prompt string.

        Returns:
            An ``LLMResponse`` with the generated answer.

        Raises:
            RuntimeError: If the Gemini API call fails.
        """
        logger.debug("Gemini generate: prompt length=%d", len(prompt))
        start = time.perf_counter()

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=prompt,
                config=self._types.GenerateContentConfig(
                    temperature=self._temperature,
                    max_output_tokens=self._max_tokens,
                ),
            )
            text = response.text if response.text else ""

            # Attempt to extract token usage
            tokens_used = 0
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                usage = response.usage_metadata
                tokens_used = getattr(
                    usage, "total_token_count", 0
                )

        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error(
                "Gemini API error after %.1fms: %s", elapsed, exc
            )
            raise RuntimeError(f"Gemini API call failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Gemini response: %d chars, %d tokens, %.1fms",
            len(text),
            tokens_used,
            elapsed_ms,
        )
        return LLMResponse(
            text=text,
            tokens_used=tokens_used,
            generation_time_ms=round(elapsed_ms, 2),
            model=self._model_name,
        )


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------


class OpenAIProvider(BaseLLMProvider):
    """LLM provider using the OpenAI API.

    Uses the ``openai`` SDK directly (not LangChain).

    Args:
        settings: Application settings with API key and model name.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialise the OpenAI client.

        Args:
            settings: Application settings.

        Raises:
            ValueError: If ``OPENAI_API_KEY`` is not set.
            ImportError: If ``openai`` is not installed.
        """
        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY must be set when using the OpenAI provider. "
                "Set it in your .env file or as an environment variable."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai is required for the OpenAI provider. "
                "Install with: pip install openai"
            ) from exc

        self._client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self._model_name = settings.OPENAI_MODEL
        self._temperature = settings.TEMPERATURE
        self._max_tokens = settings.MAX_TOKENS
        logger.info("OpenAIProvider initialised (model=%s)", self._model_name)

    def generate(self, prompt: str) -> LLMResponse:
        """Generate a response using OpenAI.

        Args:
            prompt: The full prompt string.

        Returns:
            An ``LLMResponse`` with the generated answer.

        Raises:
            RuntimeError: If the OpenAI API call fails.
        """
        logger.debug("OpenAI generate: prompt length=%d", len(prompt))
        start = time.perf_counter()

        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a precise, helpful assistant that "
                            "answers questions based only on provided context."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )

            text = response.choices[0].message.content or ""
            tokens_used = 0
            if response.usage:
                tokens_used = response.usage.total_tokens

        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error(
                "OpenAI API error after %.1fms: %s", elapsed, exc
            )
            raise RuntimeError(f"OpenAI API call failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "OpenAI response: %d chars, %d tokens, %.1fms",
            len(text),
            tokens_used,
            elapsed_ms,
        )
        return LLMResponse(
            text=text,
            tokens_used=tokens_used,
            generation_time_ms=round(elapsed_ms, 2),
            model=self._model_name,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class LLMProviderFactory:
    """Factory that creates the correct LLM provider from settings."""

    @staticmethod
    def create(settings: Settings) -> BaseLLMProvider:
        """Instantiate the LLM provider specified in settings.

        Args:
            settings: Application settings (uses ``LLM_PROVIDER``).

        Returns:
            A concrete ``BaseLLMProvider`` instance.

        Raises:
            ValueError: If the provider name is not recognised.
        """
        provider = settings.LLM_PROVIDER.lower().strip()
        if provider == "gemini":
            return GeminiProvider(settings)
        elif provider == "openai":
            return OpenAIProvider(settings)
        else:
            raise ValueError(
                f"Unknown LLM provider: '{provider}'. "
                f"Supported: 'gemini', 'openai'."
            )
