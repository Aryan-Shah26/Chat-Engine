from groq import Groq, RateLimitError, AuthenticationError, APIError

from src.core.config import settings


class LLMClient:
    """
    Thin wrapper around Groq chat completions. Every other module
    (generation, query rewriting, critic, citation checks) talks to
    this interface, not to Groq directly — swapping providers means
    editing only this file.
    """

    fallback = True  # on rate limit, retry once on the critic model; evals set False so answers never mix models

    def __init__(self, api_key: str | None = None):
        self._client = Groq(api_key=api_key or settings.groq_api_key)

    @staticmethod
    def _gen_params(max_tokens: int) -> dict:
        params = {"max_tokens": max_tokens + settings.reasoning_headroom}
        if settings.reasoning_effort:
            params["reasoning_effort"] = settings.reasoning_effort
        return params

    def complete(
        self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.2, use_critic: bool = False
    ) -> str:
        target_model = settings.critic_model if use_critic else settings.groq_model
        try:
            response = self._client.chat.completions.create(
                model=target_model,
                messages=messages,
                **self._gen_params(max_tokens),
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except RateLimitError as e:
            if not use_critic and self.fallback:
                try:
                    response = self._client.chat.completions.create(
                        model=settings.critic_model,
                        messages=messages,
                        **self._gen_params(max_tokens),
                        temperature=temperature,
                    )
                    return response.choices[0].message.content.strip()
                except Exception:
                    pass
            raise RuntimeError(f"Groq API rate limit reached ({e}). Please try again shortly.")
        except AuthenticationError:
            raise RuntimeError("Invalid Groq API key. Check your .env file.")
        except APIError as e:
            if ("rate_limit_exceeded" in str(e) or "413" in str(e)) and not use_critic and self.fallback:
                try:
                    response = self._client.chat.completions.create(
                        model=settings.critic_model,
                        messages=messages,
                        **self._gen_params(max_tokens),
                        temperature=temperature,
                    )
                    return response.choices[0].message.content.strip()
                except Exception:
                    pass
            raise RuntimeError(f"Groq API error: {e}")

    def complete_stream(
        self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.2, use_critic: bool = False
    ):
        """
        Streaming completion. Yields text chunks as they arrive.
        Caller can measure time-to-first-token by timing the first yield.
        """
        target_model = settings.critic_model if use_critic else settings.groq_model
        try:
            stream = self._client.chat.completions.create(
                model=target_model,
                messages=messages,
                **self._gen_params(max_tokens),
                temperature=temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except RateLimitError:
            raise RuntimeError("Groq API rate limit reached. Please try again shortly.")
        except AuthenticationError:
            raise RuntimeError("Invalid Groq API key. Check your .env file.")
        except APIError as e:
            raise RuntimeError(f"Groq API error: {e}")