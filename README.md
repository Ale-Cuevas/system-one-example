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

# Router LLM (el mismo Qwen nombra la ruta), para comparar con el decider
uv run system1-router --router llm -v "¿Lloverá en Madrid mañana?"

# Benchmark: tiempo, tokens y acierto por router con 24 preguntas etiquetadas
uv run system1-router-bench --routers decider,llm          # solo la etapa del router
uv run system1-router-bench --routers decider,llm,llm-qwen3.5   # añade el baseline con la misma base que el decider (Qwen3.5-2B)
uv run system1-router-bench --routers decider,llm --full   # pipeline completo
```

Con `-v`, la CLI muestra el registro completo y una línea con el tiempo y los tokens de cada etapa. Los tokens del LLM se cuentan con su tokenizer; los del decider vienen en el campo `usage` de su respuesta (si faltara, se estiman con su tokenizer y se marcan con `~`).

## Servidor del decider

Sin `--fake-router` se usa el servidor de Strands Decider en `http://127.0.0.1:8000`. Se instala una vez (torch solo CPU) y se deja corriendo en otra terminal:

```bash
# install
uv tool install strands-decider --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# start server
strands-decider serve StrandsAgents/strands-decider-2B-hobson-v19 --device cpu --port 8000 --no-warmup
```

En CPU el calentamiento del servidor tarda más de 5 minutos; `--no-warmup` lo arranca al instante (el bench hace su propia llamada de calentamiento). Más detalles en CLAUDE.md. La primera respuesta con LLM descarga unos 3 GB; después tarda unos 20-25 s en CPU.
