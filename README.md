# System 1 Router

Demo de enrutado de herramientas con un modelo "System 1": Strands Decider 2B (local) clasifica cada pregunta en una ruta (`weather`, `calendar`, `todo`, `not_applicable`), una herramienta de LangChain obtiene los datos y un LLM local (Qwen2.5-1.5B-Instruct) escribe la respuesta, siempre en español.

## Cómo funciona

```mermaid
flowchart TD
    U["Pregunta del usuario"] --> R["Router System 1<br/>Strands Decider 2B"]

    R -- "weather" --> TW["Tool Clima"]
    R -- "calendar" --> TC["Tool Calendario"]
    R -- "todo" --> TT["Tool To-Do"]
    R -- "not_applicable,<br/>confianza baja o error" --> K["Mensaje fijo<br/>(sin LLM)"]

    TW --> L["LLM<br/>Qwen2.5-1.5B-Instruct"]
    TC --> L
    TT --> L
    U -- "pregunta original" --> L

    L --> A["Respuesta final<br/>en español"]
    K --> A

    classDef io fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef router fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef tool fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef llm fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class U,A io;
    class R router;
    class TW,TC,TT tool;
    class L llm;
```

El router solo elige la ruta. La herramienta de esa ruta obtiene los datos y el LLM escribe la respuesta con ellos. Si la pregunta está fuera de alcance, la confianza es baja o el router falla, se devuelve un mensaje fijo sin usar el LLM. El diagrama completo y el detalle de cada componente están en la [especificación](system1-router-diagram.md).

## Presentación

**[presentacion-system-one.html](presentacion-system-one.html)**: diapositivas sobre los modelos de decisión (System One): qué son, cuándo convienen, qué opciones hay y este repo como ejemplo.

Es un solo archivo y no necesita instalar nada ni arrancar un servidor. GitHub muestra el código del HTML, no las diapositivas, así que clona o descarga el repo y ábrelo en el navegador:

```bash
xdg-open presentacion-system-one.html
```

En macOS usa `open` en lugar de `xdg-open`; en Windows, haz doble clic en el archivo. Se avanza con <kbd>→</kbd> y <kbd>←</kbd> (o <kbd>AvPág</kbd> y <kbd>RePág</kbd>); <kbd>Inicio</kbd> y <kbd>Fin</kbd> van a la primera y a la última.

## Cómo ejecutar la demo

### 1. Instalar

Necesitas [uv](https://docs.astral.sh/uv/getting-started/installation/) y Python 3.12 o posterior. Todo corre en CPU.

```bash
git clone git@github.com:Ale-Cuevas/system-one-example.git
cd system-one-example
uv sync
```

Para comprobar la instalación, ejecuta los tests (sin red ni modelos):

```bash
uv run pytest
```

### 2. Probar sin el servidor del decider

`--fake-router` cambia el decider por un router de palabras clave. Es la forma más rápida de ver la demo.

Interfaz web, con un chat y un diagrama que avanza paso a paso con «Siguiente». Arranca el servidor y abre <http://127.0.0.1:8080> (se para con <kbd>Ctrl</kbd>+<kbd>C</kbd>):

```bash
uv run system1-router-web --fake-router
```

Línea de comandos:

```bash
uv run system1-router --fake-router -v "¿Lloverá en Madrid mañana?"
```

La primera respuesta con LLM descarga unos 3 GB; después tarda unos 20-35 s en CPU. Con `-v`, la CLI muestra el registro completo y una línea con el tiempo y los tokens de cada etapa.

Otras preguntas para probar (el calendario de ejemplo solo tiene citas del 9 al 13 de noviembre de 2026, y el tiempo es inventado):

- `¿Qué reuniones tengo el 11 de noviembre de 2026?`
- `¿Qué tareas están pendientes?`
- `Cuéntame un chiste` (fuera de alcance: devuelve un mensaje fijo, sin usar el LLM)

### 3. Usar el decider real

Instala el servidor de Strands Decider una sola vez (torch solo CPU):

```bash
uv tool install strands-decider --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

Déjalo corriendo en otra terminal, en `http://127.0.0.1:8000`:

```bash
strands-decider serve StrandsAgents/strands-decider-2B-hobson-v19 --device cpu --port 8000 --no-warmup
```

En CPU el calentamiento tarda más de 5 minutos; `--no-warmup` lo omite. Después ejecuta los mismos comandos sin `--fake-router`:

```bash
uv run system1-router-web
```

```bash
uv run system1-router -v "¿Qué tareas están pendientes?"
```

### Elegir el router

La CLI y la web aceptan `--router`:

| Valor | Router | Necesita el servidor |
|---|---|---|
| `decider` (por defecto) | Strands Decider 2B | Sí |
| `fake` (igual que `--fake-router`) | Palabras clave | No |
| `llm` | El mismo Qwen que escribe la respuesta nombra la ruta | No |
| `llm-qwen3.5` | Qwen3.5-2B-Base, el modelo base del decider | No |

## Benchmark

Mide tiempo, tokens y acierto de cada router con 24 preguntas etiquetadas. Si incluye `decider`, el servidor tiene que estar en marcha.

```bash
# solo la etapa del router
uv run system1-router-bench --routers decider,llm

# añade el router con la misma base que el decider
uv run system1-router-bench --routers decider,llm,llm-qwen3.5

# pipeline completo, con el LLM final
uv run system1-router-bench --routers decider,llm --full
```

Los tokens del LLM se cuentan con su tokenizer; los del decider vienen en el campo `usage` de su respuesta (si faltara, se estiman con su tokenizer y se marcan con `~`).

Los resultados están en [bench-results.md](bench-results.md).

## Configuración

Se cambia con variables de entorno. Las más útiles:

| Variable | Por defecto | Para qué sirve |
|---|---|---|
| `S1_ROUTER_URL` | `http://127.0.0.1:8000` | Dirección del servidor del decider |
| `S1_ROUTER_TIMEOUT_S` | `30` | Tiempo máximo de espera al decider, en segundos |
| `S1_CONFIDENCE_THRESHOLD` | `0.3` | Confianza mínima para aceptar una ruta (valor provisional, sin ajustar) |
| `S1_LLM_MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | LLM que escribe la respuesta |
| `S1_CALENDAR_CSV` | `src/system1_router/data/calendar.csv` | Datos del calendario |

La lista completa está en [config.py](src/system1_router/config.py).

## Más documentación

- [system1-router-diagram.md](system1-router-diagram.md): especificación del diseño, con el diagrama del flujo.
- [bench-results.md](bench-results.md): resultados del benchmark y sus salvedades.
- [design-note-agentic-system1.md](design-note-agentic-system1.md): propuesta para llevar la idea a un flujo agéntico real (sin implementar).
- [CLAUDE.md](CLAUDE.md): arquitectura del código y guía para modificarlo.
