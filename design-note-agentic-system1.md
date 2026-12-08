# Nota de diseño: un router System 1 en un flujo agéntico real

**Estado: propuesta, sin implementar.** El código y la especificación
([system1-router-diagram.md](system1-router-diagram.md)) no cambian. Esta nota describe cómo se ampliaría la
demo para un uso real, sobre todo con escalado a un modelo más grande y tareas de varios pasos.

## Idea

- **System 1** (el decider): responde preguntas cerradas y rápidas, como qué hacer ahora.
- **System 2** (un LLM capaz de planificar y llamar herramientas): se usa solo cuando System 1 no basta.
- **Código**: valida, ejecuta, limita y registra. Ningún modelo ejecuta nada sin pasar por él.

El objetivo es que System 1 resuelva la mayoría fácil y que los casos difíciles escalen, en lugar de fallar.

## Flujo propuesto

```mermaid
flowchart TD
    U["Mensaje + estado de la conversación"] --> R{"System 1<br/>¿siguiente acción?"}
    R -->|error o timeout| S2
    R -->|confianza baja| S2["System 2<br/>(LLM grande: razona y elige herramienta)"]
    R -->|fuera de alcance| C["Respuesta constante"]
    R -->|ruta clara| A["Argumentos<br/>reglas o LLM con esquema"]
    S2 -->|llamada a herramienta| V
    S2 -->|falta información| Q["Preguntar al usuario"]
    S2 -->|puede responder ya| F
    A --> V{"Validación y permisos"}
    V -->|falta o no es válido| Q
    V -->|acción que modifica datos| OK["Confirmación del usuario"]
    V -->|válido| T["Herramienta<br/>ok / data / error"]
    OK -->|aceptada| T
    OK -->|rechazada| F
    T --> M{"¿Quedan pasos?<br/>(y no se ha llegado al límite)"}
    M -->|sí| R
    M -->|no| F["LLM redacta la respuesta"]
```

## 1. Escalado

| Situación | Demo actual | Propuesta |
|---|---|---|
| Confianza por debajo del umbral | `CLARIFICATION_MESSAGE` | Escalar a System 2; preguntar solo si System 2 tampoco lo sabe |
| Error o timeout del router | `ROUTER_ERROR_MESSAGE` | Escalar a System 2 |
| `not_applicable` | Mensaje constante | Igual, salvo que el producto quiera conversación general |

- System 2 recibe las mismas herramientas con sus esquemas Pydantic, y pasa por la misma validación.
- El Qwen2.5-1.5B actual no es un buen System 2: como router acertó 20 de 24. Haría falta un modelo mayor.
- **Coste esperado por pregunta** = `t_S1 + p_escalado × t_S2`. Frente a usar siempre System 2 para elegir,
  solo compensa si `t_S1 < (1 − p_escalado) × t_S2`. Hay que vigilar `p_escalado`.

## 2. Varios pasos

Ejemplo: «¿Qué reuniones tengo mañana y qué tiempo hará en Madrid?»

- Tras cada herramienta se vuelve a preguntar a System 1, con un estado compacto:

  ```text
  Petición: <mensaje original>
  Hecho: calendar(date=2026-12-09) -> 2 eventos
  ```

- Las opciones son las rutas actuales más `done` (la petición ya está cubierta).
- **Límites en código:** máximo de pasos (por ejemplo, 4), no repetir la misma herramienta con los mismos
  argumentos y un tiempo total máximo. Si se alcanza un límite, se responde con lo que haya y se dice qué falta.
- Si el siguiente paso depende del resultado anterior de forma compleja («si llueve, mueve la reunión»), es
  trabajo de System 2.
- El LLM final recibe la lista de resultados, no solo uno.

## 3. Estado de la conversación

Para que «¿y pasado mañana?» funcione, System 1 necesita contexto: los últimos turnos o un resumen con la
última ruta, lugar y fecha. El límite de contexto del decider es de unos 4K tokens, así que conviene resumir.
Los extractores de argumentos también tendrían que heredar los valores que falten, y decirlo en la respuesta.

## 4. Preguntas rápidas adicionales

Además de la ruta, System 1 puede contestar otras preguntas cerradas (`choice` o `score`): urgencia, posible
inyección de instrucciones, datos personales, o si la acción modifica algo. Son una señal, no la única defensa:
los permisos y las confirmaciones se deciden en código.

## 5. Qué medir

- Tasa de escalado y acierto en lo que **no** se escala (con la confianza como filtro).
- Rutas equivocadas con confianza alta: es el fallo más caro, porque nadie lo revisa.
- Precisión de los argumentos por herramienta (hoy el bench solo mide la ruta).
- Latencia de principio a fin, pasos por petición y veces que se llega al límite.

## 6. Orden de implementación sugerido

1. Conjunto etiquetado más grande, con preguntas ambiguas y de varios pasos, para calibrar el umbral.
2. Escalado a System 2 por baja confianza o fallo del router.
3. Bench de argumentos: reglas frente a LLM con esquema.
4. Bucle de varios pasos con `done` y límites.
5. Estado de conversación, confirmaciones y preguntas adicionales.

## Sin comprobar

- Que el decider elija bien `done` o el siguiente paso con el estado compacto. Sus datos de entrenamiento
  incluyen ficheros «multistep», pero no se ha medido aquí.
- El formato de las preguntas `score` en el servidor (la demo solo usa `choice`).
- El umbral de confianza: `0.3` sigue siendo un valor provisional.
