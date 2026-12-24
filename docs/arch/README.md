# Архитектурные схемы drcode (archify)

Интерактивные standalone-диаграммы (dark/light, экспорт SVG), собранные скиллом
archify по исходникам репозитория. Ревизия-источник:
`f475d23beacdac8f969f99d4a479c97c34d6ed7e`. Все диаграммы прошли автоматические
гейты finalize (validate/deliver/check/browser-check); визуального просмотра не было.

| Диаграмма | Тип | О чём |
| --- | --- | --- |
| [system-architecture.html](system-architecture.html) | architecture | Система целиком: TUI → core-пайплайн → ран агента, тулы, TaskManager, хранилище, MCP, LLM API |
| [worktree-isolation-workflow.html](worktree-isolation-workflow.html) | workflow | Изоляция задачи в worktree и судьба ветки `drcode/<id>`: drcode не мержит сам |
| [tool-call-sequence.html](tool-call-sequence.html) | sequence | Ход агента: вызов инструмента через `tool_runtime` и деградация сбоя (ModelRetry / service event) |
| [context-dataflow.html](context-dataflow.html) | dataflow | Поток контекста: транскрипт + промпты → сборка хода → компакция/выгрузка → модель → сайдкар |
| [task-lifecycle.html](task-lifecycle.html) | lifecycle | Машина состояний задачи (TaskStatus): queued → active → testing → completed + hold/draft/clarification |
| [task-storage-erd.html](task-storage-erd.html) | erd | Схема хранения задач и целей (JSON-документы): Task, PendingInput, Clarification, TaskEvent, Goal |
| [task-domain-class.html](task-domain-class.html) | class | Домен задач: TaskManager, Task, Storage и перечисления TaskStatus / TaskKind / VerificationStatus |
| [package-tree.html](package-tree.html) | tree | Дерево пакета src/drcode: под-пакеты и ключевые модули |
| [release-timeline.html](release-timeline.html) | timeline | История релизов v0.1.0 → v0.12.1 по датам git-тегов |
| [agent-run-waterfall.html](agent-run-waterfall.html) | waterfall | Хронология одного хода агента — длительности иллюстративные |

Примечания к чтению:

- У каждой диаграммы карточки раскрывают ключевые инварианты (core/ без textual,
  «инструментальный сбой не убивает ран», «drcode никогда не мержит сам»).
- Diagrams без файловых доказательств (timeline, waterfall) помечены:
  даты — из git-тегов, длительности — иллюстративные.
- Кандидаты (JSON) диаграмм лежат вне репозитория. *Обновление:* машины-чеки
  (`*.finalize*.json`, `*.delivery.json`, `*.browser-check.json`) в каталоге
  отсутствуют — по-видимому, не коммитились; гейты прошли в момент сборки
  (см. строку о ревизии выше), но файлов-доказательств рядом с HTML нет.
