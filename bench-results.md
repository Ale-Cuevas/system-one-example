# Resultados: Strands Decider frente a dos routers LLM

**Montaje.** Los tres routers se ejecutaron en local, en CPU, con las mismas 24 preguntas etiquetadas (6 por
ruta, en español y en inglés;
[`src/system1_router/data/bench_questions.csv`](src/system1_router/data/bench_questions.csv)). Los dos
routers LLM reciben las mismas instrucciones y descripciones de ruta que el decider:

- **Decider:** Strands Decider 2B (`hobson-v19`), un Qwen3.5-2B-Base con LoRA y una cabeza de selección. Puntúa
  las cuatro rutas en un solo paso y se sirve por HTTP.
- **Router LLM (Qwen2.5-1.5B):** el mismo modelo que escribe las respuestas finales.
- **Router LLM (Qwen3.5-2B-Base):** el modelo del que parte el decider, sin ajustar, con el mismo prompt. Es la
  comparación de velocidad justa: misma arquitectura, mismo tamaño.

Solo se midió la etapa de enrutado, y la primera llamada fue de calentamiento y no se cuenta.

Comando: `uv run system1-router-bench --routers decider,llm,llm-qwen3.5`

| | Strands Decider 2B | Router LLM (Qwen2.5-1.5B) | Router LLM (Qwen3.5-2B-Base) |
|---|---|---|---|
| Promedio tiempo por pregunta | 1,87 s | 5,02 s | 10,80 s |
| Mediana tiempo / p95 | 1,84 s / 2,09 s | 4,93 s / 5,42 s | 10,50 s / 12,91 s |
| Input tokens por pregunta | 112,9 | 112,5 | 117,9 |
| Output tokens por pregunta | 1,0 | 1,3 | 2,75 |
| Acierto | 24/24 (100 %) | 20/24 (83 %) | 21/24 (88 %) |
| Decider más rápido | | 3,1 s menos (2,7x) | 8,9 s menos (5,8x) |

**Tiempo.** Aquí está casi todo el ahorro. Frente al router de la misma base (Qwen3.5-2B), el decider enruta
5,8 veces más rápido y ahorra unos 8,9 s por pregunta. Frente al Qwen2.5-1.5B, que es más pequeño, es 2,7 veces
más rápido y ahorra unos 3,1 s. El decider y el router Qwen3.5 tienen el mismo modelo, así que la diferencia no
viene del tamaño: viene de cómo contestan. El decider puntúa las rutas en un solo paso hacia delante, y el
router LLM tiene que generar texto token a token. Los tiempos del decider también son los más estables: el 5 %
de preguntas más lentas tarda como mucho 2,1 s.

**Tokens.** El uso de tokens es casi el mismo en los tres. Todos leen un prompt de unos 113–118 tokens, y los
routers LLM solo escriben una etiqueta de 1 a 3 tokens. Con este montaje, el decider no ahorra tokens de
forma apreciable.

**Acierto.** El decider acertó las 24. Los routers LLM fallaron así:

- Qwen2.5-1.5B (4 fallos):
  - mandó «¿Estoy ocupado el lunes por la tarde?» a `todo` en vez de a `calendar`;
  - mandó un chiste y «Who wrote Don Quixote?» a `todo` en vez de a `not_applicable`;
  - ante «Translate 'good morning' into French.» no dio ninguna etiqueta (error del router).
- Qwen3.5-2B-Base (3 fallos), los tres mandados a `not_applicable` por error:
  - «¿Hará frío en Bilbao el 12 de noviembre?» (era `weather`);
  - «¿Ya he terminado la tarea de la compra?» y «¿Qué me queda por hacer de mi lista?» (eran `todo`).

## Salvedades

- Son los resultados de una sola ejecución en una sola CPU, así que los tiempos absolutos cambiarán en
  otro equipo.
- Con solo 24 preguntas, la diferencia de acierto entre los routers LLM y el decider se apoya en 3 o 4
  preguntas. No es una prueba estadística fuerte.
- El tiempo del decider incluye la llamada HTTP al servidor local, y los routers LLM se ejecutan dentro del
  proceso.
- Qwen3.5 usa capas de atención lineal. Faltan `flash-linear-attention` y `causal_conv1d`, así que
  `transformers` usa la versión lenta de referencia en PyTorch. Esto afecta igual al servidor del decider y al
  router Qwen3.5 (los dos entornos tienen las mismas versiones de `torch` y `transformers`, y ninguno tiene
  esos paquetes), y los dos paquetes solo funcionan en GPU NVIDIA. Con otro entorno, los tiempos de los dos
  cambiarían juntos.
- Qwen3.5-2B-Base no está ajustado para seguir instrucciones. Parte de sus fallos puede venir de eso, no
  de la arquitectura.
- Los tokens del decider son los que informa su propio servidor; los del LLM se cuentan con su tokenizer.
- El router LLM no puede decir cuánta seguridad tiene, así que el umbral de confianza nunca filtra sus
  elecciones.
- No se midió el pipeline completo. Escribir la respuesta tarda unos 16 s por pregunta (según una sola
  ejecución) y es igual con todos los routers. Por eso, de principio a fin, el ahorro frente al router
  Qwen2.5 sería los mismos ~3 s sobre un total de unos 18–22 s.
