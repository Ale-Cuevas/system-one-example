"""Shared test doubles."""

from typing import Any

from langchain_core.language_models import FakeListChatModel


class WordTokenizer:
    """One token per whitespace-separated word."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[str]:
        return text.split()


class TokenizedFakeLLM(FakeListChatModel):
    """A fake chat model that exposes a tokenizer and a chat template, like ChatHuggingFace."""

    tokenizer: Any = None
    seen_kwargs: list[dict] = []

    def model_post_init(self, context: Any) -> None:
        self.tokenizer = WordTokenizer()
        self.seen_kwargs = []

    def _to_chat_prompt(self, messages) -> str:
        return "\n".join(str(m.content) for m in messages)

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_kwargs.append(kwargs)
        return super()._call(messages, stop, run_manager, **kwargs)
