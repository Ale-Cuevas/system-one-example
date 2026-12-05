# System 1 Router: especificación del diagrama (v11)

Origen: diagrama dibujado a mano por Alejandro (etiquetas originales en español; traducidas al inglés en v4 y de vuelta al español en v7, ver `label_to_id`).
Propósito: presentación breve sobre cómo usar un modelo System 1 para enrutar herramientas. Modelo mostrado: **Strands Decider 2B**, ejecutado en local.

Idioma: este documento está en español. En el código, los identificadores, las rutas (`weather`, `calendar`, `todo`, `not_applicable`) y los comentarios siguen en inglés. Las claves YAML de la sección 2 también siguen en inglés, porque reflejan nombres del código.

Registro de cambios
- v1: solo Laya; la pregunta original también va al LLM final; herramientas especificadas; constante de respaldo; gestión de fallos del router; multietiqueta en pausa.
- v2: el mensaje de `not_applicable` se devuelve directamente (se salta el LLM); los errores de las herramientas se capturan dentro de la herramienta y se pasan al LLM como resultado de la herramienta.
- v3: el modelo router pasa de Laya a Strands Decider 2B (local, una pregunta "choice" sobre las 4 etiquetas); aprobada la extracción de argumentos dentro de cada herramienta; política de fallos reescrita en torno a la puntuación de confianza devuelta.
- v4: todo traducido al inglés; las preguntas con baja confianza piden aclaración al usuario (CLARIFICATION_MESSAGE); la extracción de argumentos usa un parser por ahora.
- v5: confirmada la extracción de lugar basada en reglas; si falta el lugar o la fecha se devuelve un error específico; confirmado el esquema del CSV del calendario; no quedan preguntas abiertas bloqueantes.
- v6: primera implementación (`src/system1_router/`). Stack: uv, LangChain, esquemas Pydantic para las herramientas. El LLM final es Qwen2.5-1.5B-Instruct en local con Hugging Face transformers. Strands Decider se instala y se sirve con uv; su formato de petición/respuesta se verificó contra strands-decider 0.3.0. La herramienta del tiempo es un stub determinista. Las entradas del calendario llevan además una hora ya formateada para el LLM.
- v7: el agente responde siempre y solo en español. El prompt del LLM está en español; los tres mensajes constantes, los errores de las herramientas ("lugar no encontrado", "fecha no encontrada") y los datos simulados (condiciones del tiempo, tareas, títulos del calendario) también. La hora preformateada pasa de `start_time_12h` ("4:00 PM") a `start_time_24h` ("16:00"). Las preguntas pueden llegar en español o en inglés: dateparser usa `es` y `en`, el patrón de lugar acepta "en <Lugar>" y el router de palabras clave (`FakeRouter`) reconoce palabras en español. El resultado de la herramienta se envía al LLM sin escapar los acentos. Esta especificación vuelve a estar en español.
- v8: colores en el diagrama Mermaid: la pregunta del usuario y la respuesta final en azul, el modelo System 1 en ámbar, las herramientas en verde; el LLM en rojo (fondo rojo claro y borde rojo). Sin cambios de comportamiento.
- v9: interfaz web local para la demo (`uv run system1-router-web`): chat a la izquierda y el diagrama del agente a la derecha, que se ilumina etapa por etapa (router → herramienta o constante → LLM) y se pausa entre etapas hasta pulsar «Siguiente». El pipeline se expone como generador de pasos (`iter_steps`); `run()` lo consume entero. Sin cambios en el enrutado.
- v10: medición de tiempo y de tokens, y un router LLM para comparar. Cada ejecución registra `router_name`, `timings_ms` (router, tool, llm y total = suma de las etapas) y `tokens` (router y llm). El router se elige con `--router {decider,fake,llm}`: `llm` le pide al mismo Qwen2.5-1.5B que nombre la ruta, con las mismas instructions y criteria que el decider. Los tokens del LLM se cuentan con su tokenizer; los del decider salen del campo `usage` de su respuesta (strands-decider 0.3.0 lo devuelve) y, si falta, se estiman con su tokenizer (0 de salida). Nuevo comando `uv run system1-router-bench` con un conjunto de 24 preguntas etiquetadas.
- v11: segundo router LLM de comparación, `llm-qwen3.5`: el mismo Qwen/Qwen3.5-2B-Base del que parte el decider (hobson-v19 es un LoRA r=16 más una cabeza de selección sobre esa base), con el mismo prompt, para que la comparación de velocidad sea justa (misma arquitectura y tamaño). `--router {decider,fake,llm,llm-qwen3.5}`; `S1_ROUTER_LLM_QWEN35_MODEL_ID` cambia el modelo. El bench calcula el ahorro frente a cada router `llm*` (JSON: `savings` con claves `<router>_vs_<baseline>`, en lugar de `savings_vs_llm`). Primera ejecución real con el servidor del decider (solo router, 24 preguntas): ver `bench-results.md` y `open_questions`. Sin cambios en el flujo por defecto.

## 1. Flujo (Mermaid)

```mermaid
flowchart LR
    U["Pregunta del usuario"] --> R["Redirigir pregunta<br/>MODELO SYSTEM 1: Strands Decider 2B (local)<br/>(alternativas para comparar: router LLM, --router llm o llm-qwen3.5)"]

    R -- "weather" --> TW["Tool Clima<br/>extrae lugar + fecha y llama"]
    R -- "calendar" --> TC["Tool Calendario<br/>extrae fecha, lee el CSV simulado"]
    R -- "todo" --> TT["Tool To-Do<br/>devuelve dict tarea -> estado"]
    R -- "not_applicable" --> NA["NOT_APPLICABLE_MESSAGE<br/>(constante)"]
    R -. "confianza baja" .-> CL["CLARIFICATION_MESSAGE<br/>(constante)"]
    R -. "error / timeout" .-> ERR["ROUTER_ERROR_MESSAGE<br/>(constante)"]

    TW -- "resultado de la herramienta" --> L
    TC -- "resultado de la herramienta" --> L
    TT -- "resultado de la herramienta" --> L
    U -- "pregunta original" --> L

    NA --> A
    CL --> A
    ERR --> A

    L["LLM: Qwen2.5-1.5B-Instruct (local, HF)<br/>(pregunta + resultado -> respuesta final, solo en español)"] --> A["Respuesta final"]

    M["Métricas por ejecución<br/>timings_ms + tokens (router, llm)"]
    R -. "tiempo, tokens" .-> M
    L -. "tiempo, tokens" .-> M

    classDef io fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef router fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef tool fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef llm fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    class U,A io;
    class R router;
    class TW,TC,TT tool;
    class L llm;
    class M io;
```

## 2. Componentes (YAML)

```yaml
pipeline: system1_router_v10
language: es               # idioma de este documento y de todas las respuestas del agente
answer_language: es        # el agente responde solo en español, sea cual sea el idioma de la pregunta
question_languages: [es, en]

stack:
  env: uv                  # uv sync / uv run / uv tool; nada de pip ni venv a mano
  orchestration: LangChain (Runnables de langchain-core, StructuredTool; langchain-huggingface)
  tool_schemas: Pydantic (args_schema por herramienta; ToolResult para las salidas)
  code: src/system1_router/

label_to_id:               # etiqueta del boceto original -> identificador en el código (en inglés)
  "Pregunta Usuario": user_question
  "Redirigir Pregunta": router
  "System 1 Laya": "router (ahora Strands Decider 2B)"
  clima: weather
  calendario: calendar
  "Lista TO-DO": todo
  "No-Aplica": not_applicable
  "Tool Clima": weather_tool
  "Tool Calendario": calendar_tool
  "Tool To-Do": todo_tool
  'String "no Aplica"': NOT_APPLICABLE_MESSAGE
  Llamando: "llamada a la herramienta"
  Respuesta: "resultado de la herramienta / respuesta final"

nodes:
  - id: user_question
    label: "Pregunta del usuario"
    type: input
    description: Texto del usuario tal cual, en español o en inglés. Incluye la fecha y el lugar cuando la pregunta es sobre el tiempo.

  - id: router
    label: "Redirigir pregunta"
    type: system1_router          # clasificación rápida en un solo paso; no genera texto, devuelve probabilidades
    model: Strands Decider 2B     # pesos abiertos (Apache 2.0), se ejecuta en local; checkpoints vistos: hobson-v19, hobson-v21
    base_model: Qwen/Qwen3.5-2B-Base con LoRA (r=16) y cabeza de selección "pointer" (verificado en hobson_config.json de hobson-v19); arquitectura híbrida con 18 de 24 capas de atención lineal
    deployment:
      host: PC local de 32 GB, basta con CPU (GPU opcional)
      install_command: "uv tool install strands-decider --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match"   # torch solo CPU
      serve_command: "strands-decider serve StrandsAgents/strands-decider-2B-hobson-v19 --device cpu --port 8000 --no-warmup"
      checkpoint_note: el checkpoint de referencia actual del README es strands-decider-2B-qwen3.5-v1-2610; v19 sigue publicado
      local_api: http://127.0.0.1:8000/v1/systemone   # comprobación de salud: GET /health
      context_limit: ~4K tokens
      first_request_note: medir los tiempos después del calentamiento; poner el timeout del cliente por encima de la latencia medida en CPU
    input: user_question
    request_body: {state: "<pregunta del usuario>", questions: {route: <pregunta de abajo>}}   # verificado: strands_decider/schema.py (0.3.0)
    question:                     # pregunta "choice" de System One
      type: choice
      name: route
      instructions: "Which capability does the user's question need?"   # se deja en inglés en el código, ver open_questions
      criteria:                   # opción -> descripción (la redacción forma parte del "prompt"; hay que ajustarla)
        weather: "weather forecast or conditions for a place and date"
        calendar: "events, meetings or schedule on a given date"
        todo: "to-do tasks and whether they are done"
        not_applicable: "anything else, not covered by the other options"
    response_shape:               # se encuentra en answers.route de la respuesta
      choice: etiqueta principal
      probabilities: {weather: float, calendar: float, todo: float, not_applicable: float}
      confidence: float           # la devuelve el modelo: (N * p_max - 1) / (N - 1); reparto uniforme = 0 y certeza = 1
    multi_label: false            # EN PAUSA: revisar cuando el resto esté afinado
    failure_policy: ver "router_failures" abajo
    fake_router: FakeRouter (palabras clave en inglés y en español, sin acentos) para tests y demos sin servidor
    selection: --router {decider,fake,llm,llm-qwen3.5} en la CLI, la web y el benchmark (por defecto decider; --fake-router = --router fake)
    tokens: los del objeto "usage" de la respuesta (verificado en strands_decider/schema.py 0.3.0: SystemOneResponse.usage {input_tokens, output_tokens}); si falta, se estiman con el tokenizer del decider (S1_DECIDER_TOKENIZER_ID) sobre pregunta + instructions + criteria, con 0 de salida y estimated=true
    no_warmup_note: en CPU el calentamiento del servidor tarda más de 5 minutos; con --no-warmup arranca enseguida y el benchmark hace su propio calentamiento

  - id: llm_router
    label: "Router LLM (solo para comparar)"
    type: llm_router              # la alternativa habitual a un modelo System 1; no forma parte del flujo por defecto
    model: el mismo Qwen/Qwen2.5-1.5B-Instruct que el LLM final (se carga una sola vez)
    code: src/system1_router/llm_router.py (LLMRouter)
    prompt: las mismas instructions y criteria que el decider, en inglés; "responde solo con el nombre de una opción"
    max_new_tokens: 10            # S1_ROUTER_LLM_MAX_NEW_TOKENS; se aplica por llamada con pipeline_kwargs
    parsing: minúsculas y sin acentos; primera etiqueta de ruta encontrada ("not applicable" y "to-do" también valen)
    on_unparseable: RouterError -> ROUTER_ERROR_MESSAGE (fail closed, sin reintento: la decodificación es determinista)
    probabilities: one-hot sobre la ruta elegida; confidence siempre 1.0 (sintética), así que el umbral no la filtra
    tokens: contados exactamente con el tokenizer del modelo y su plantilla de chat

  - id: llm_router_qwen35
    label: "Router LLM Qwen3.5 (solo para comparar)"
    type: llm_router              # misma clase LLMRouter, con otro modelo y name="llm-qwen3.5"
    model: Qwen/Qwen3.5-2B-Base   # la base del decider, sin ajustar y sin tuning de instrucciones; S1_ROUTER_LLM_QWEN35_MODEL_ID
    code: src/system1_router/llm_router.py (LLMRouter(model_id=..., name="llm-qwen3.5")), make_router("llm-qwen3.5")
    why: comparar velocidad con la misma arquitectura y tamaño que el decider; el router "llm" (Qwen2.5-1.5B) es más pequeño y de otra arquitectura
    caveat: transformers usa la versión lenta de referencia para la atención lineal (faltan flash-linear-attention y causal_conv1d, solo GPU); el servidor del decider tiene el mismo entorno (torch 2.15.0+cpu, transformers 5.22.2), así que afecta igual a los dos
    other: igual que llm_router (prompt, max_new_tokens, parsing, fail closed, confidence sintética)

  - id: weather_tool
    label: "Tool Clima"
    type: tool
    triggered_by: weather
    edge_label: "Llamando"
    argument_extraction:
      date: dateparser (search_dates, idiomas es y en) con una referencia "today" explícita para fechas relativas como "mañana" o "tomorrow"
      place: basado en reglas por ahora (patrón "en <Lugar>" / "in <Lugar>", con "de" / "del" entre palabras en mayúscula, o una lista de ciudades conocidas con nombres en español y en inglés); NER es una posible mejora
      on_missing: devuelve {"ok": false, "error": "lugar no encontrado"} o {"ok": false, "error": "fecha no encontrada"}; después el LLM se lo pide al usuario
    returns: el tiempo para esa fecha y lugar (condition, temp_min_c, temp_max_c, precipitation_chance); condition va en español ("soleado", "lluvia ligera", ...)
    status: stub (determinista)   # mismos datos falsos para el mismo lugar y fecha; más adelante se puede sustituir por una API real

  - id: calendar_tool
    label: "Tool Calendario"
    type: tool
    triggered_by: calendar
    argument_extraction:
      date: dateparser, el mismo helper que la herramienta del tiempo
      on_missing: devuelve {"ok": false, "error": "fecha no encontrada"}   # no se usa hoy por defecto
    data_source: calendario simulado cargado desde un archivo CSV (títulos en español)
    csv_columns: [date, start_time, title]
    returns: las entradas del calendario de ese día, ordenadas por hora, cada una con un start_time_24h extra (p. ej. "16:00")   # el LLM de 1.5B convirtió 16:00 en "2:00 PM" cuando tenía que hacerlo él

  - id: todo_tool
    label: "Tool To-Do"
    type: tool
    triggered_by: todo
    argument_extraction: ninguna
    data_source: diccionario en el código (tareas en español)
    returns: dict {tarea: estado}; el estado es "hecha" o "pendiente"

  - id: not_applicable
    label: "NOT_APPLICABLE_MESSAGE"
    type: constant                # una variable en el código, no una llamada a un modelo
    triggered_by: not_applicable
    value: "No puedo responder a esta pregunta, haz otra."
    meaning: la pregunta está fuera de las capacidades del agente
    skips_llm: true               # se devuelve directamente como respuesta final

  - id: clarification
    label: "CLARIFICATION_MESSAGE"
    type: constant
    triggered_by: confianza del router por debajo del umbral
    value: "No estoy seguro de qué me preguntas. ¿Puedes reformularlo o dar más detalles?"
    meaning: el router no pudo decidir, así que se pide al usuario que aclare (no se llama a ninguna herramienta)
    skips_llm: true

  - id: router_error
    label: "ROUTER_ERROR_MESSAGE"
    type: constant
    triggered_by: timeout o error del router después de un reintento
    value: "Algo ha salido mal, inténtalo de nuevo."
    skips_llm: true

  - id: llm
    label: "LLM"
    type: llm                     # dibujado en rojo
    model: Qwen/Qwen2.5-1.5B-Instruct   # local, CPU, HF transformers con LangChain (HuggingFacePipeline + ChatHuggingFace); ~3 GB de descarga la primera vez
    loading: lazy                 # solo se carga cuando se ejecuta una ruta con herramienta; las respuestas constantes nunca lo cargan
    prompt_language: es           # el prompt de sistema está en español: un modelo de 1.5B mantiene mejor el idioma así
    inputs:
      - user_question
      - resultado de la herramienta (datos, o un objeto de error creado por el try/except de la herramienta), como JSON sin escapar los acentos
    role: responder a la pregunta original, siempre y solo en español, usando el resultado de la herramienta; si el resultado es un error, explicarlo al usuario con palabras sencillas

  - id: metrics
    label: "Métricas (no forma parte del flujo)"
    type: metrics
    record_fields:
      router_name: strands_decider | llm | fake
      timings_ms: "{router, tool, llm, total}; solo las etapas que se ejecutaron; total = suma de las etapas (las pausas de la web no cuentan); llm incluye la carga del modelo la primera vez"
      tokens: "{router, llm}: {input_tokens, output_tokens, estimated} o null si no se pueden contar"
    why_count_ourselves: ChatHuggingFace con un pipeline local no rellena usage_metadata

  - id: bench
    label: "Benchmark (no forma parte del flujo)"
    type: tool_cli
    command: uv run system1-router-bench --routers decider,llm,llm-qwen3.5 [--warmup 1] [--full] [--json]
    questions: src/system1_router/data/bench_questions.csv (24 preguntas etiquetadas, 6 por ruta, en español y en inglés)
    modes:
      router_only: por defecto; mide solo la etapa del router (el LLM final es igual con los dos routers)
      full: el pipeline entero, con el LLM final
    reports: n, acierto, errores, latencia media/p50/p95, tokens medios de entrada/salida, y el ahorro de cada router no LLM frente a cada router "llm*" por pregunta y por 1000 preguntas
    warmup: las primeras preguntas se ejecutan sin contarlas (ver first_request_note)

  - id: final_answer
    label: "Respuesta final"
    type: output

  - id: demo_ui
    label: "Interfaz de demo (no forma parte del flujo)"
    type: ui
    command: uv run system1-router-web [--router decider|fake|llm|llm-qwen3.5]   # http://127.0.0.1:8080
    code: src/system1_router/web.py (FastAPI) + web_static/index.html (HTML/JS sin dependencias ni CDN)
    steps: pipeline.iter_steps genera un Step por etapa (router, tool | constant, llm); cada etapa solo se ejecuta al pulsar «Siguiente»
    layout: chat a la izquierda; a la derecha este mismo diagrama, con los colores de v8, y los datos de la etapa activa (probabilidades, resultado de la herramienta o texto constante)
    metrics: cada etapa muestra su tiempo y sus tokens; el nodo del router se rotula según router_name (GET /api/info)

edges:
  - {from: user_question, to: router}
  - {from: user_question, to: llm,             label: original_question}
  - {from: router, to: weather_tool,    label: weather}
  - {from: router, to: calendar_tool,   label: calendar}
  - {from: router, to: todo_tool,       label: todo}
  - {from: router, to: not_applicable,  label: not_applicable}
  - {from: router, to: clarification,   label: "confianza < umbral", style: dashed}
  - {from: router, to: router_error,    label: "error / timeout", style: dashed}
  - {from: weather_tool,  to: llm, label: tool_result}
  - {from: calendar_tool, to: llm, label: tool_result}
  - {from: todo_tool,     to: llm, label: tool_result}
  - {from: not_applicable, to: final_answer}
  - {from: clarification,  to: final_answer}
  - {from: router_error,   to: final_answer}
  - {from: llm, to: final_answer}

router_failures:           # política recomendada
  1_invalid_label: casi imposible, porque la salida es una probabilidad sobre una lista fija de opciones; aun así se comprueba la forma de la respuesta
  2_error_or_timeout: reintentar una vez y después ROUTER_ERROR_MESSAGE
  3_low_confidence: si la confianza está por debajo del umbral, no llamar a ninguna herramienta; devolver CLARIFICATION_MESSAGE
  4_threshold: elegirlo con un pequeño conjunto etiquetado (p. ej. 30-50 preguntas por ruta) probando umbrales; no copiar un número a ciegas
  5_logging: registrar {question, probabilities, confidence, chosen_route, reason: ok | low_confidence | timeout | error | genuine_not_applicable}
  6_fail_closed: no adivinar nunca una herramienta cuando no se puede confiar en el router

on_hold:
  - Enrutado multietiqueta (p. ej. tiempo + calendario en una sola pregunta). Con un decider podrían ser varias preguntas sí/no (noul) o la lista de probabilidades.

tool_failures:
  where: dentro de cada herramienta, con try/except
  on_exception: devolver {"ok": false, "error": "<descripción breve en español>"} como resultado de la herramienta
  on_success: devolver {"ok": true, "data": ...}
  llm_behaviour: el LLM final lee el resultado y explica el error con palabras sencillas, en español (sin trazas de error ni rutas de archivos)
  note: "no hay entradas para esa fecha" es un resultado válido (ok=true, datos vacíos), no una excepción

decisions_log:
  - La extracción de argumentos se hace dentro de cada envoltorio de herramienta; el router solo devuelve la etiqueta (aprobado).
  - El modelo router es Strands Decider 2B (aprobado).
  - El mensaje de not_applicable se salta el LLM (aprobado).
  - Los errores de las herramientas se capturan en la herramienta y se pasan al LLM (aprobado).
  - Las preguntas con baja confianza piden aclaración al usuario (aprobado).
  - La extracción de argumentos usa un parser por ahora, no un LLM (aprobado).
  - La extracción del lugar se basa en reglas por ahora (aprobado).
  - Si falta la fecha se devuelve el error específico "fecha no encontrada" en lugar de usar hoy (aprobado).
  - Columnas del CSV del calendario: date, start_time, title (aprobado).
  - Stack: uv para entornos y herramientas, LangChain para el pipeline, esquemas Pydantic para las herramientas (aprobado).
  - LLM final: Qwen2.5-1.5B-Instruct, modelo local de Hugging Face en CPU (aprobado).
  - El router sigue siendo Strands Decider 2B servido por HTTP (aprobado).
  - La herramienta del tiempo es un stub determinista para v1 (aprobado).
  - El agente responde siempre y solo en español (aprobado).
  - Los comentarios y los identificadores del código siguen en inglés; esta especificación está en español (aprobado; sustituye a "la especificación y el diagrama están totalmente en inglés" de v4).
  - La demo usa una interfaz web local con pausas entre etapas; el pipeline se expone como generador de pasos para que la interfaz y la CLI compartan el mismo código; FastAPI + HTML estático (aprobado).
  - Para medir el ahorro del decider se añade un router LLM de comparación que usa el mismo Qwen2.5-1.5B (aprobado).
  - Se añade un segundo router LLM de comparación con Qwen3.5-2B-Base, la base del decider, para una comparación de velocidad justa (aprobado).
  - Los tokens del decider se toman del "usage" de su respuesta; si falta, se estiman con su propio tokenizer (solo los archivos del tokenizer) y la salida cuenta como 0 (aprobado).
  - El tiempo total de una ejecución es la suma de las etapas, no el tiempo de reloj (aprobado).

open_questions:
  - Crear un pequeño conjunto de preguntas etiquetadas para ajustar el umbral de confianza y la redacción de los criterios.
  - Cómo se cruza la fecha extraída con las filas del CSV (v1 implementa una coincidencia exacta de día).
  - Ejecución real con el servidor del decider (v11, CPU, 24 preguntas, solo router, sin contar el calentamiento): decider 24/24, 1,87 s, ~113 tokens de entrada y 1 de salida según su "usage"; router LLM Qwen2.5-1.5B 20/24 (1 salida sin etiqueta), 5,02 s, 2,7x más lento que el decider; router LLM Qwen3.5-2B-Base 21/24, 10,80 s, 5,8x más lento (la comparación justa, misma base). El ahorro está en la latencia y en el acierto, no en los tokens. Una sola ejecución y diferencias de acierto de 3 o 4 preguntas: repetir con más preguntas. Falta probar el pipeline completo con el decider real (--full).
  - La confianza del router LLM es sintética (siempre 1.0), así que el umbral no lo filtra; para compararlos en igualdad de condiciones habría que leer las logprobs de cada etiqueta.
  - Si las instructions y los criteria del router deben pasar al español ahora que las preguntas llegan sobre todo en español. Se han dejado en inglés hasta poder medirlo con el router real.
```
