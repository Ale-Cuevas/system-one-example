# System 1 Router

Demo de enrutado de herramientas con un modelo "System 1": Strands Decider 2B (local) clasifica cada pregunta en una ruta (`weather`, `calendar`, `todo`, `not_applicable`), una herramienta de LangChain obtiene los datos y un LLM local (Qwen2.5-1.5B-Instruct) escribe la respuesta, siempre en español.

Especificación: [system1-router-diagram.md](system1-router-diagram.md).

## Uso

```bash
uv sync
uv run pytest

# CLI
uv run system1-router --fake-router -v "¿Lloverá en Madrid mañana?"

# Interfaz web de demo: chat + diagrama que avanza paso a paso con «Siguiente»
uv run system1-router-web --fake-router      # abre http://127.0.0.1:8080
```

Sin `--fake-router` se usa el servidor de Strands Decider en `http://127.0.0.1:8000` (ver CLAUDE.md para instalarlo y arrancarlo). La primera respuesta con LLM descarga unos 3 GB; después tarda unos 20-25 s en CPU.
