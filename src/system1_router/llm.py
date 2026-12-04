"""Final-answer LLM: a local Hugging Face instruct model on CPU, wrapped as a LangChain chat model."""

from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from system1_router import config
from system1_router.schemas import TokenUsage

# The prompt is written in Spanish on purpose: a 1.5B model sticks to the answer language far
# better when the instructions themselves are in that language.
SYSTEM_PROMPT = (
    "Eres un asistente útil que siempre contesta en español, aunque la pregunta esté escrita en "
    "otro idioma.\n"
    "Responde a la pregunta del usuario usando solo el resultado de la herramienta.\n"
    'El resultado de la herramienta es JSON. Si "ok" es true, responde a partir de "data"; una '
    "lista vacía o datos vacíos significan que no hay nada que contar, así que dilo. Copia las "
    "horas, fechas y números exactamente como aparecen en los datos; para las horas usa el valor "
    'de "start_time_24h" tal cual.\n'
    'Si "ok" es false, explica el "error" al usuario con palabras sencillas y, si falta algo '
    "(como un lugar o una fecha), pídeselo. No menciones nunca JSON, trazas de error ni rutas de "
    "archivos. Escribe solo la respuesta, breve, sin repetir estas instrucciones."
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Pregunta: {question}\n\nResultado de la herramienta: {tool_result}\n\n"
            "Respuesta breve en español:",
        ),
    ]
)


@lru_cache(maxsize=1)
def load_local_llm(
    model_id: str = config.LLM_MODEL_ID, max_new_tokens: int = config.LLM_MAX_NEW_TOKENS
) -> BaseChatModel:
    """Load the HF model once (the first call downloads it into the HF cache)."""
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

    pipeline = HuggingFacePipeline.from_model_id(
        model_id=model_id,
        task="text-generation",
        device=-1,  # CPU
        pipeline_kwargs={
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "return_full_text": False,
        },
    )
    return ChatHuggingFace(llm=pipeline)


def build_answer_chain(llm: BaseChatModel) -> Runnable:
    """{question, tool_result (JSON string)} -> final answer string."""
    return PROMPT | llm | StrOutputParser()


def count_usage(llm: Any, messages: list[BaseMessage], output: BaseMessage) -> TokenUsage | None:
    """Tokens one chat call used, or None when they can't be counted.

    A local `ChatHuggingFace` reports no `usage_metadata`, so the prompt is rendered with the model's
    own chat template (exactly what the pipeline sees) and counted with its tokenizer.
    """
    tokenizer = getattr(llm, "tokenizer", None)
    to_prompt = getattr(llm, "_to_chat_prompt", None)
    if tokenizer is not None and to_prompt is not None:
        prompt_text = to_prompt(messages)
        return TokenUsage(
            input_tokens=len(tokenizer.encode(prompt_text, add_special_tokens=False)),
            output_tokens=len(tokenizer.encode(str(output.content), add_special_tokens=False)),
        )
    meta = getattr(output, "usage_metadata", None)
    if meta:
        return TokenUsage(input_tokens=meta["input_tokens"], output_tokens=meta["output_tokens"])
    return None


def generate_answer(llm: BaseChatModel, inputs: dict[str, str]) -> tuple[str, TokenUsage | None]:
    """{question, tool_result} -> (final answer, tokens used). Same prompt as `build_answer_chain`."""
    messages = PROMPT.invoke(inputs).to_messages()
    output = llm.invoke(messages)
    return StrOutputParser().invoke(output), count_usage(llm, messages, output)
