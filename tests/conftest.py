import pytest

from system1_router import config


@pytest.fixture(autouse=True)
def no_decider_tokenizer(monkeypatch):
    """Tests never download the decider tokenizer: an empty id turns the estimate off."""
    monkeypatch.setattr(config, "DECIDER_TOKENIZER_ID", "")
