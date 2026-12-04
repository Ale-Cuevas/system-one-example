# Resultados: Strands Decider frente al router LLM

**Montaje.** Los dos routers se ejecutaron en local, en CPU, con las mismas 24 preguntas etiquetadas (6 por
ruta, en español y en inglés;
[`src/system1_router/data/bench_questions.csv`](src/system1_router/data/bench_questions.csv)). El router
LLM es el mismo Qwen2.5-1.5B que escribe las respuestas finales, y recibe las mismas instrucciones y
descripciones de ruta que el decider. Solo se midió la etapa de enrutado, y la primera llamada fue de
calentamiento y no se cuenta.

Comando: `uv run system1-router-bench --routers decider,llm`

| | Strands Decider 2B | Router LLM (Qwen 1.5B) | Diferencia |
|---|---|---|---|
| Promedio tiempo por pregunta | 1,90 s | 5,03 s | **3,13 s más rápido (2,6x)** |
| Mediana tiempo / p95 | 1,90 s / 2,02 s | 5,05 s / 5,37 s | |
| Input tokens por pregunta | 112,9 | 112,5 | +0,4 para el decider |
| Output tokens  por pregunta | 1,0 | 1,3 | −0,3 para el decider |
| Acierto | 24/24 (100 %) | 20/24 (83 %) | |

**Tiempo.** Aquí está casi todo el ahorro. El decider enruta 2,6 veces más rápido: ahorra unos 3,1 s por
pregunta, o unos 52 minutos por cada 1000 preguntas. Además, sus tiempos son más estables: el 5 % de
preguntas más lentas tarda como mucho 2,0 s, frente a 5,4 s con el router LLM.

**Tokens.** El uso de tokens es casi el mismo en los dos. Ambos routers leen el mismo prompt de unos 113
tokens, y el router LLM solo escribe una etiqueta de 1 o 2 tokens. Por cada 1000 preguntas, el decider usa
en total unos 90 tokens más. Así que, con este montaje, el decider no ahorra nada en tokens.

**Acierto.** El router LLM eligió mal la ruta 3 veces y una vez no dio ninguna:

- mandó un chiste y una pregunta de cultura general a `todo`;
- mandó «¿Estoy ocupado el lunes por la tarde?» a `todo` en vez de a `calendar`;
- ante «Translate 'good morning' into French» respondió sin más «Bonjour».

El decider acertó las 24.

## Salvedades

- Son los resultados de una sola ejecución en una sola CPU, así que los tiempos absolutos cambiarán en
  otro equipo.
- Los tokens del decider son los que informa su propio servidor; los del LLM se cuentan con su tokenizer.
- El router LLM no puede decir cuánta seguridad tiene, así que el umbral de confianza nunca filtra sus
  elecciones.
- No se midió el pipeline completo. Escribir la respuesta tarda unos 16 s por pregunta (según una sola
  ejecución) y es igual con los dos routers. Por eso, de principio a fin, el ahorro sería los mismos ~3 s
  sobre un total de unos 18–22 s.
