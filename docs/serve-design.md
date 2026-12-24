# `drcode serve`: headless HTTP/WS-сервер поверх `core/` — проектная записка спайка

> **Статус: спайк отработал, план реализован.** Пакет `src/drcode/server/`
> существует целиком (хост-шов `ServerHost`, JSONL-стрим, aiohttp-REST,
> auth, WebSocket-канал — эпики E1–E3, см. докстринг `server/__init__.py`);
> флаг `drcode serve` подключён в `src/drcode/__init__.py`; aiohttp переведён
> в runtime-зависимости; `desktop/` — клиент `drcode serve`. Раздел §1 ниже —
> исторический (утверждения вида «AsyncioWorkerRuntime не использует никто»
> относились к моменту спайка и больше не верны); живую ценность сохранили
> §3 (протокол блоков — на него ссылается докстринг `server/__init__.py`)
> и §6 (смета TUI-фронтенда).

Паттерн OpenCode: CLI-ядро поднимает сервер (`drcode serve`), внешние клиенты
(web UI / desktop shell) ходят по JSON-API — REST для команд, WebSocket для
live-стрима. Записка фиксирует вердикт реализуемости, разбор шва
`PipelineHost`, схему событий, смету web-фронтенда и декомпозицию на эпики.

## 1. Вердикт

**Каркас реализуем без единой правки в `core/` — только новый слой
поверх, `src/drcode/server/`.**

Основания:

- Шов `PipelineHost` спроектирован именно под это: «a future GUI implements
  the same protocol its own way» (`src/drcode/core/host.py:11-14`). Пайплайн
  держит только ссылку `host` (`src/drcode/core/state.py:76`), никакого
  знания о Textual.
- Оркестратор очереди `_advance()` — UI-нейтральный, живёт в
  `src/drcode/core/pipeline.py:418` (объявление в `state.py:448`). TUI его
  только вызывает. Серверу не нужно переписывать машину состояний.
- Worker-контракт уже имеет готовую asyncio-реализацию без Textual:
  `AsyncioWorkerRuntime` (`src/drcode/core/worker_runtime.py:71`) — реестр
  по группам, exclusive-группы отменяют предыдущего occupant,
  `cancel_all` для teardown. **Сейчас её не использует никто** — это
  готовый кирпич, заложенный под будущие шеллы.
- Состояние чат-вью, нужное стриму (`viewed_id`, `_chat_epoch`,
  `view_task()`, `_write_chat`, `_touch_activity`), — в `CoreState`
  (`state.py:762, 1079, 395, 414, 356`), а не в TUI-слоях.
- Событийная шина для рассылки клиенту тоже готова: слушатели
  TaskManager (`add_status_listener` / `add_removal_listener` /
  `add_completion_listener` / `add_creation_listener`,
  `task_manager.py:367-387`).
- `tests/test_core_purity.py` сканирует только `src/drcode/core/` — пакет
  `drcode/server/` его не задевает (импортировать textual в server можно,
  в core — нельзя; сервер textual не нужен вовсе).

### Скрытая работа (что реально придётся достроить)

1. **Серверный `PipelineHost` не существует.** Единственная реализация —
   `TextualHost` (`src/drcode/tui/host.py:21`, монтируется в
   `tui/app.py:542`). Существующий headless-путь (`--bug-report` /
   `--feature-request` / `--git-hub-sync`, `src/drcode/cli.py`) пайплайн
   НЕ запускает — только кладёт задачи в очередь («the pipeline itself is
   left to the next interactive start»). Никогда ещё ни один ран не
   проходил без TUI. `ServerHost` — первый.
2. **Сборка графа слоёв.** Сегодня `DrCodeApp` собирает все pipeline-слои
   как миксины одного класса (`tui/app.py:119`: `ChatViewLayer,
   ActionsLayer, PipelineLayer, App[None]`). Серверу нужен эквивалент:
   тот же набор core-миксинов (agent-run, tester, resolver, compaction,
   deps, net) над `CoreState` с `ServerHost`. Чисто конструкторная
   работа, но требует аккуратной инвентаризации MRO (TUI-слои
   отфильтровать, core-слои собрать).
3. **`host_call_after_refresh` — семантика «после перерисовки» не
   переносится буквально**: у сервера нет refresh-паса. Замена —
   немедленный вызов или `loop.call_soon`. Нужен аудит каждого места
   вызова (см. §2).
4. **`stream_epoch` / `view_task()`-ререндер.** При смене просматриваемой
   задачи пайплайн повышает epoch и осиротивает блоки, перенося
   накопленный текст через `set_content(old.get_content())`
   (`pipeline_stream.py:124-135, 163-170`). Web-клиент должен понимать
   событие `view_reset` и перерисовывать timeline; серверные блоки обязаны
   накапливать контент локально (`get_content()` читается пайплайном
   обратно).
5. **Replay истории.** У клиента два источника: персистентные транскрипты
   (`<id>.transcript.json`, lazy `Task.messages`) для прошлых узлов и
   live-блоки для текущего. WS-канал должен уметь отдавать историю при
   подключении (это не скрытая правка core, но обязательный слой сервера).

## 2. Трансляция `PipelineHost` в WS-события

Контракт: `src/drcode/core/host.py:63-139`; референс-реализация:
`src/drcode/tui/host.py:21`.

| Метод | Сегодня (Textual) | Сервер (aiohttp) | Сложность |
|---|---|---|---|
| `host_active` | `not app._exit and app.is_running` | `not self._shutting_down` | тривиально |
| `host_notify(msg, …)` | `App.notify` (тост) | WS `{"event":"notify",…}` всем клиентам | тривиально |
| `host_set_timer(delay, cb)` | `App.set_timer` | `asyncio.get_running_loop().call_later` | тривиально |
| `host_call_after_refresh(cb, …)` | `App.call_after_refresh` | `loop.call_soon(cb, *args)`; аудит мест вызова — нет refresh-паса | низкая, с оговоркой |
| `host_spawn_worker(factory, …)` | `App.run_worker` | **`AsyncioWorkerRuntime.spawn`** (готово) | тривиально |
| `host_log(msg)` | `App.log` | лог-файл сервера / structlog | тривиально |
| `host_model_status_is_error()` | CSS-класс виджета | локальный флаг в `ServerHost` | тривиально |
| `host_publish_model_status(label, state)` | header-виджет | state-флаг + WS `{"event":"model_status",…}` | тривиально |
| `host_new_reasoning_block(at)` | `ReasoningBlock(at)` | `ServerStreamBlock(kind="reasoning", at)` → события | средняя (см. §3) |
| `host_new_assistant_block()` | `AssistantBlock()` | `ServerStreamBlock(kind="assistant")` | средняя |
| `host_new_tool_call_block(text)` | `ToolCallBlock(text)` | одно событие `block_new` c полным текстом | тривиально |

Ключевой вывод: **таймеры и воркеры — не проблема.** `host_set_timer` и
`host_spawn_worker` сегодня завязаны на Textual только через `TextualHost`;
обе замены — однострочные на asyncio-примитивах, и для воркеров
реализация уже написана (`AsyncioWorkerRuntime`). Единственный метод с
нетривиальной семантикой — `host_call_after_refresh`.

## 3. Жизненный цикл `StreamBlock` → JSON

Создание блоков и рост стрима: `src/drcode/core/pipeline_stream.py`
(`NodeStreamView.feed`, `:93-110`; переключение thinking→text:
`:121-179`). Клиенту нужен поток событий, изоморфный протоколу блока
(`host.py:23-60`):

```jsonc
// сервер -> клиент, поле stream; каждый блок адресуется id + task + epoch
{"event":"block_new",    "task":"t1","epoch":2,"block":"b7","kind":"reasoning","at":"…"}
{"event":"block_begin",  "task":"t1","epoch":2,"block":"b7"}
{"event":"block_append", "task":"t1","epoch":2,"block":"b7","text":"…delta…"}
{"event":"block_thinking","task":"t1","epoch":2,"block":"b7","on":true}
{"event":"block_finish", "task":"t1","epoch":2,"block":"b7"}
{"event":"block_content","task":"t1","epoch":2,"block":"b7","text":"полный текст"}
//                         ^ replay истории и перенос при осиротении (set_content)
{"event":"view_reset",   "task":"t1","epoch":3}   // view_task() сменил поколение
```

Требования к `ServerStreamBlock`:

- накапливает текст локально (пайплайн вызывает `get_content()` при
  переносе, `pipeline_stream.py:134, 169`);
- держит `at` и `stream_epoch` (пайплайн присваивает epoch сам,
  `pipeline_stream.py:129`);
- `append` батчится (коалесинг дельт, как в desktop-мосте —
  `desktop/server.py:25-34`, COALESCE-подход), иначе reasoning-стрим
  породит сотни WS-кадров в секунду;
- tool-call блок — одно сообщение с полным `call_text`, без дельт.

Классификация дельт уже сделана в core (`stream_delta`,
`pipeline_stream.py:39-66`: PartStartEvent/PartDeltaEvent →
Thinking/TextPartDelta) — сервер её переиспользует как есть.

## 4. Стек и транспорт

- **aiohttp `>=3.9,<4`** — уже в `dev`-группе (`pyproject.toml:131-138`,
  комментарий: «aiohttp backs the desktop shell's ws/pty bridge
  (desktop/server.py) AND its tests»). Проект уже имеет живой образец
  aiohttp-сервера с WS — `desktop/server.py` (token, loopback,
  коалесинг кадров, flow-control). Референс проверен в бою.
  - Следствие: для runtime-сервера aiohttp переводится из `dev` в
    runtime-зависимости (или extra `serve`) с сохранением верхней
    границы — принцип 6286f01b.
- **Транспорт**: REST (aiohttp-роуты) для команд + один WS-канал
  `/ws?token=…` на клиента для событий (стрим-блоки, notify,
  task-status, model-status). Разделение desktop-моста на text-JSON и
  binary-кадры здесь не нужно: всё — text-JSON.
- **Аутентификация** — по образцу `desktop/server.py`: bind строго на
  `127.0.0.1`, ephemeral-порт, случайный per-run token (`secrets`),
  токен в query WS (`/ws?token=<token>&client=<id>`) и в заголовке
  REST-запросов; порт и токен печатаются в stdout при старте (их читает
  спавнящий процесс — desktop shell / скрипт). Плюс проверка `Host`
  header'а (DNS-rebinding guard, как в `mcp/guard.py:66`).
- **Точка входа**: флаг `drcode serve [--project PATH] [--port N]` в
  `src/drcode/__init__.py` рядом с существующими headless-флагами
  (`__init__.py:235-279` — готовый шаблон «cheap flags before heavy
  imports»).
- **Расположение**: `src/drcode/server/` — по соседству с `core/`, но не
  внутри: чистота core сохраняется (`tests/test_core_purity.py`
  проверяет только core/), импорты только `drcode.core.*` +
  `drcode.task_manager` и пр. В `drcode.spec` сервер попадает в бандл
  вместе с пакетом; для desktop-схемы (payload = unmodified onedir) это
  прозрачно — сервер это просто ещё один режим запуска payload'а.

## 5. REST-поверхность (кандидаты эндпоинтов из TaskManager)

Все операции уже существуют и вызываются TUI; сервер — тонкая обёртка
над `TaskManager` (`task_manager.py`):

| Операция | Метод | TaskManager |
|---|---|---|
| список задач | `GET /tasks` | `all_tasks` (`:641`), `active` (`:648`), `queued` (`:660`) |
| одна задача | `GET /tasks/{id}` | `get` (`:644`) |
| создать | `POST /tasks` | `create` (`:792`), `finish_draft` (`:933`) |
| правка | `PATCH /tasks/{id}` | `edit_task` (`:894`), `set_kind` (`:1049`), `set_dependencies` (`:1068`) |
| ввод пользователя | `POST /tasks/{id}/input` | `send` (`:956`; дедуп ре-сендов внутри) |
| hold / возобновить | `POST /tasks/{id}/hold` | `set_hold` (`:1349`) |
| завершить (research) | `POST /tasks/{id}/done` | `mark_done` (`:1385`) |
| отменить | `POST /tasks/{id}/cancel` | `cancel` (`:1488`) |
| события задач | WS (см. §3) | слушатели `:367-387` |

Продвижение очереди после мутаций — `schedule_advance`-паттерн
(`agent_tools.py:370`, `mcp/mutations.py:114` уже делают то же самое из
не-TUI контекстов: сервер повторяет его — вызвать `_advance()`
отложенно, не из тела синхронной мутации).

## 6. Инвентаризация TUI (смета web-фронтенда; НЕ задача спайка)

`src/drcode/tui/` — ~65 модулей, ~30 экранов/диалогов + 8 «слоёв»-миксинов
(`DrCodeApp = ChatViewLayer, ActionsLayer, PipelineLayer, App`,
`tui/app.py:119`). Группировка по весу:

- **Ядро (высший приоритет, ~5 поверхностей)**: chat-view (главный экран:
  стрим-блоки, timeline, ввод — `chat_view.py`, `chat_timeline.py`,
  `blocks.py`), sidebar/список задач (`sidebar*.py`, `task_status_view.py`),
  header (`header*.py`), ввод новой задачи (`inputs.py`, `actions_forms.py`).
- **Жизненный цикл задач (~8)**: lifecycle-действия (`actions_lifecycle.py`
  — cancel/hold/mark_done/set_kind/deps), формы (`actions_forms.py`),
  dependency-picker (`deps_picker.py`), confirm-диалоги (`confirm_dialog.py`),
  activity (`activity_view.py`), todo-панель, search (`search_dialog.py`).
- **Merge-комплекс (самый тяжёлый для web)**: `merge/` (5 модулей:
  ConflictScreen, diff-вью, check-вью), `merge_screen.py`,
  `unmerged_screen.py`, `actions_merge.py`.
- **Настройки (~10 диалогов)**: model catalog (`model_setup_app.py` —
  отдельное приложение ~1100 строк), github/notifications/task-settings/
  project-model-settings dialogs, goals (`goal_screen.py` — 3 экрана),
  principles (`principles_screen.py`), agent chains, skills install.
- **Служебное**: stats, clipboard diag, voice, attach, duplicate-launch.

**Смета: ~25–30 view-поверхностей; ядро (chat + список задач + ввод) —
5–6 поверхностей закрывают ~80 % сценариев наблюдения и управления
задачами.** Настройки и merge — вторая очередь.

## 7. Декомпозиция на будущие feature-задачи (эпики)

Цепочка с физическими зависимостями (общие файлы → последовательное
merge- порядка):

1. **E1 — ServerHost + headless-сборка пайплайна** (без HTTP).
   Deliverable: ран одной задачи без Textual, события блоков — в
   JSONL/stdout. Файлы: `src/drcode/server/host.py`,
   `src/drcode/server/app_state.py` (сборка core-миксинов), тесты.
   Опирается на: `core/worker_runtime.AsyncioWorkerRuntime`,
   `core/pipeline.py:_advance`. Верифицирует гипотезу `host_call_after_refresh`.
2. **E2 — aiohttp-транспорт: REST + аутентификация + `drcode serve`**
   (зависит от E1; физически пересекается по pyproject → после E1).
   Deliverable: `drcode serve` поднимает сервер; REST-эндпоинты §5;
   token/loopback по образцу desktop/server.py. Файлы:
   `src/drcode/server/web.py`, `src/drcode/server/auth.py`,
   `src/drcode/__init__.py`, `pyproject.toml` (aiohttp → runtime).
3. **E3 — WS-канал стрима** (зависит от E1, E2).
   Deliverable: live-блоки §3 + replay истории + `view_reset`;
   коалесинг дельт. Файлы: `src/drcode/server/blocks.py`,
   `src/drcode/server/stream_ws.py`.
4. **E4 — упаковка** (зависит от E2): `drcode.spec` (сервер в бандл),
   smoke-тест headless-рана в frozen-бандле; опционально перевод
   desktop shell с PTY-моста на JSON-API (отдельное решение).

## 8. Вертикальный срез (описание; код в спайк не пишется)

Минимальная демонстрация «один WS-канал стрима одного рана»:

```
drcode serve --project /path/to/proj
  → ServerHost += AsyncioWorkerRuntime + loop.call_later
  → CoreState-миксины (agent-run слой) собраны без Textual
  → POST /tasks {"text": "…"}; POST /tasks/{id}/input
  → _advance() → run_agent → NodeStreamView.feed
      → ServerStreamBlock.append → WS {"event":"block_append",…}
  → клиент (wscat) видит reasoning/assistant стрим в реальном времени
```

Не реализовано в спайке сознательно: правки любых исходников
(`server/` — новый код, не правка core), tester/resolver-раны,
аутентификация тоньше token/loopback, история за пределами текущего рана.
