# Эксперименты на L4 в существующем Colab

## Короткая проверка вариантов prefill

В Colab с L4 запусти только ячейку **Short prefill variants**. Она использует кешированные веса и TRT-окружение. Если чего-то нет, `PREPARE_MISSING` скачает или соберёт нужные компоненты и запустит короткий прогон. Для весов из другого каталога укажи `TRT_MODEL`. Ячейка **Prepare and run** запускает отдельный бенчмарк переноса KV.

```python
from pathlib import Path
import signal
import subprocess as sp
import sys

VARIANTS = "batch-ab"  # @param ["single-pass", "direct-kv", "chunked", "hybrid", "all", "ple-ab", "swa-ab", "batch-trt", "batch-ab"]
LENGTH_SET = "short"  # @param ["short", "1k-4k", "both"]
HYBRID_PREFILL = "direct-kv"  # @param ["single-pass", "direct-kv", "chunked"]
BATCH_SIZES = "1,2,4,8"  # @param {type:"string"}
BATCH_LENGTHS = "1024,2048,4096"  # @param {type:"string"}
BATCH_INCLUDE_MIXED = True  # @param {type:"boolean"}
BATCH_REPEATS = 1  # @param {type:"integer"}
BATCH_DECODE_TOKENS = 4  # @param {type:"integer"}
BATCH_KV_POOL_FRACTION = 0.25  # @param {type:"number"}
BATCH_PIPELINES = "trt-pruned"  # @param {type:"string"}
PREPARE_MISSING = True  # @param {type:"boolean"}
TRT_MODEL = ""  # @param {type:"string"}


def run_live(args, cwd=None):
    with sp.Popen(args, cwd=cwd, stdout=sp.PIPE, stderr=sp.STDOUT,
                  text=True, encoding="utf-8", errors="replace") as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            code = proc.wait()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            raise
    if code:
        raise sp.CalledProcessError(code, args)


base = Path("/content/kv-cache-bridge-l4")
branch = "l4-single-pass-prefill"
if not base.is_dir():
    base = Path("/content/kv-cache-bridge-prefill")
    if not base.is_dir():
        print("Cloning the prefill benchmark branch", flush=True)
        run_live(["git", "clone", "--depth", "1", "--single-branch", "--branch", branch,
                  "https://github.com/Ferraronp/kv-cache-bridge.git", str(base)])
print("Fetching the prefill benchmark branch", flush=True)
run_live(["git", "-C", str(base), "fetch", "--no-tags", "origin", branch])
rev = sp.check_output(["git", "-C", str(base), "rev-parse", "FETCH_HEAD"], text=True).strip()
checkout = Path(f"/content/kv-prefill-{rev}")
if not checkout.exists():
    run_live(["git", "-C", str(base), "worktree", "add", "--detach", str(checkout), rev])
print(f"Running {VARIANTS} on {LENGTH_SET} ({rev[:8]})", flush=True)
if VARIANTS in ("batch-trt", "batch-ab"):
    args = [sys.executable, "-u", "-m", "colab_t4.batch_bench", "--batch-sizes", BATCH_SIZES,
            "--repeats", str(BATCH_REPEATS), "--tokens", str(BATCH_DECODE_TOKENS),
            "--kv-pool-fraction", str(BATCH_KV_POOL_FRACTION)]
    if VARIANTS == "batch-trt":
        args.append("--trt-only")
    else:
        args.extend(["--lengths", BATCH_LENGTHS, "--pipelines", BATCH_PIPELINES])
        if not BATCH_INCLUDE_MIXED:
            args.append("--no-mixed")
else:
    args = [sys.executable, "-u", "-m", "colab_t4.prefill_smoke", "--variants", VARIANTS,
            "--length-set", LENGTH_SET, "--hybrid-prefill", HYBRID_PREFILL]
if PREPARE_MISSING:
    args.append("--prepare-missing")
if TRT_MODEL:
    args.extend(["--trt-model", TRT_MODEL])
run_live(args, cwd=checkout)
```

| Режим | Что измеряет |
| --- | --- |
| `chunked` | Текущий TRT с чанками по 512. |
| `single-pass` | TRT с одним проходом по всему промпту. |
| `direct-kv` | Один проход с использованием свежих K и V в слоях, которые их записывают. Страницы KV заполняются для разделяющих кэш слоёв, decode и экспорта. |
| `hybrid` | TRT prefill → FP16 KV через CUDA IPC → llama.cpp decode. В том же прогоне обе модели остаются в VRAM, пока отдельно измеряются нативные TRT и llama.cpp. |
| `all` | Четыре режима последовательно. В гибриде используется выбранный `HYBRID_PREFILL`. |
| `ple-ab` | CPU PLE и GPU PLE последовательно, по пять замеров на 82 и 4096 токенах. Только TRT, чанки по 512, отдельный профиль после замеров. |
| `swa-ab` | Single-pass SDPA против single-pass с FlashInfer FA2 в локальных слоях, по три замера на 82, 1024 и 4096 токенах. |
| `batch-trt` | Короткая проверка нативного TRT на однородных батчах из 1024-токенных запросов. |
| `batch-ab` | A/B на одном и том же префиксе с полным TRT-forward и с остановкой после KV-пишущих слоёв. В том же прогоне измеряются нативный TRT, нативный llama.cpp и прежний гибрид. |

`LENGTH_SET = "short"` проверяет 82, 512 и 513 токенов, `"1k-4k"` проверяет 1024, 2048 и 4096, а `"both"` включает все шесть длин. Каждый из трёх TRT-режимов делает по два замера и выдаёт один токен. Гибридный запуск делает по одному замеру на каждую из трёх конфигураций и выдаёт четыре токена. Окно локального attention Gemma‑4 равно 512 во всех режимах.

Путь к `summary.json` печатается в конце. Для TRT там есть число и размеры проходов, время prefill, задержка до первого токена, пиковые аллокации PyTorch и сравнение первого токена в A/B. Для гибрида отдельно записаны первое событие от TRT, первый токен llama.cpp, время handoff и число переиспользованных токенов. Сырые замеры и логи лежат в том же каталоге.

Для `ple-ab` используются фиксированные длины и две отдельные загрузки одного W8A16-чекпойнта. В `summary.json` сохраняются фактическое расположение PLE, время prefill, TTFT, VRAM и отдельные профили PLE, attention и CUDA-ядер с GEMM/GEMV/matmul в имени. Времена CPU и GPU в профиле могут перекрываться. Профилированные запросы идут после замеров и не входят в медианы.

В `swa-ab` обе конфигурации используют CPU PLE, FP16 KV и прогревают все три длины перед замерами. FlashInfer получает исходные GQA-головки и параметр окна. На глобальных слоях работает Efficient SDPA. Перед замерами результат локального FA2 сверяется с Math SDPA для выбранных длин. Файл `summary.json` содержит сравнение `swa_comparison`, а лог и `swa-fa2/efficient_probe.json` содержат диагностику выбранных ядер.

В `batch-trt` используются кешированные TRT и W8A16-чекпойнт. Для каждого размера сводка показывает число запросов, переданных планировщику вместе, размер первого prefill-forward и пиковый размер decode-forward. Если размер меньше запрошенного, прогон сохраняет диагностику пула KV и отмечает размер как ошибку.

Colab по умолчанию запускает `batch-ab` с `BATCH_PIPELINES = "trt-pruned"` на размерах 1, 2, 4, 8 с однородными контекстами 1024, 2048 и 4096 токенов и смешанными батчами. Через запятую можно выбрать `trt`, `trt-pruned`, `llama`, `hybrid`, `hybrid-full-prefix` и `hybrid-kv-only`. Значение `"all"` запускает все шесть режимов. Движки выбираются по списку и загружаются по одному разу для каждого размера. TRT использует CPU PLE и общий бюджет контекстного forward в `512 × batch_size` токенов. Размер KV-страницы и шаг планировщика V2 заданы независимо от бюджета и равны 512. Планировщик получает все запросы вместе и выделяет не больше 512 токенов на запрос за forward. Эффективные параметры записываются в `batch-<size>-trt/run_status.json`. Гибрид переносит FP16 KV готовых последовательностей из живых страниц TRT напрямую в слоты llama.cpp.

`trt-pruned` пишет KV для всех токенов промпта в слоях 0–23. В слоях 24–41 он оставляет последнюю позицию завершившегося промпта и позиции активного decode. Промежуточные чанки пропускают эти слои, когда ни одна последовательность в проходе ещё не готова к выдаче токена. Первый токен и весь дальнейший decode выполняет TRT. Выбор `"trt,trt-pruned"` добавляет сравнение `trt_prune_comparison`; ускорения считаются на совпавших расписаниях и выходных токенах. Счётчики `shared_tail_rows` и `shared_tail_full_rows` показывают фактическое и исходное число строк хвоста в контекстных проходах.

Чтобы повторить только длинный батч, задай `BATCH_SIZES = "8"`, `BATCH_LENGTHS = "4096"`, `BATCH_INCLUDE_MIXED = False` и `BATCH_PIPELINES = "trt-pruned,hybrid-kv-only"`. TRT освобождает устаревшие страницы локального KV между чанками. Если планировщик не может взять следующий чанк, `batch-8-trt.log` покажет позиции запросов и остаток страниц по каждому окну attention.

В `hybrid-full-prefix` TRT прогоняет первые `N−1` токенов через все 42 слоя. В `hybrid-kv-only` он считает тот же префикс через слои 0–23, без финальной нормализации и `lm_head`. Оба режима передают KV префикса и подают последний исходный токен в llama.cpp на позиции `N−1`. Первый токен ответа берётся из логитов этого вызова. Для завершения запроса PyExecutor требует один внутренний токен. В KV-only он получается из служебных нулевых логитов, и воркер исключает его из результата. PLE использует тот же расчёт, что и полный проход.

`trt` означает нативный TRT → TRT с полным prefill и decode. `llama` означает нативный llama.cpp → llama.cpp. `hybrid_vs_native` в `summary.json` сравнивает полный цикл на одинаковых повторах. `vs_trt_pruned_speedup` больше 1 означает выигрыш гибрида у оптимизированного TRT. Если выбрать все режимы, `vs_fastest_including_trt_pruned_speedup` сравнит гибрид с самым быстрым из трёх нативных вариантов.

`batch-bench/<timestamp>/summary.json` содержит `tail_comparison` с попарными ускорениями prefill, TTFT и полного времени батча. Ускорения считаются по парам с одинаковыми выходными токенами и одинаковой последовательностью слотов и позиций в контекстных forward TRT. TTFT измеряется от старта гибридного пайплайна до сигнала llama.cpp о готовности первого токена ответа для всего батча. При выборе обоих гибридов с префиксом для каждого размера отдельная проверка на 514 токенах (или на максимальной заданной длине, если она меньше) сверяет SHA-256 импортированного KV каждого слота и всех первых логитов. Она записывает `batch-<size>-tail-io.json` вне измерений скорости. `measurements.jsonl` содержит фактическую ширину контекстных и decode-forward, размеры групп переноса и токены.

## Эксперименты с переносом KV

Дождись завершения текущей ячейки с бенчмарком. Новый запуск использует прежние зависимости, скачанные веса, CUDA-бэкенд b13030, патченую `libllama`, IPC-библиотеку и SM89 cubin из `/content/kv-cache-bridge-state`. Он собирает только исполнитель `kv_llama_experiment` и кеширует его по хешу исходников. Ноутбук и существующий каталог репозитория можно оставить открытыми. Если ранее был задан `KV_BRIDGE_STATE`, оставь это значение в окружении.

## Подхватить обновление

Добавь ячейку в уже работающий Colab. Она создаёт отдельный git worktree. Старый checkout, его локальные правки, файлы окружения и результаты остаются на месте.

```python
from pathlib import Path
import subprocess as sp
import sys

base = Path("/content/kv-cache-bridge-l4")
branch = "l4-resident-kv-fp8"
sp.run(["git", "-C", str(base), "fetch", "--no-tags", "origin", branch], check=True)
rev = sp.check_output(["git", "-C", str(base), "rev-parse", "FETCH_HEAD"], text=True).strip()
root = Path(f"/content/kv-cache-bridge-exp-{rev[:10]}")
checkout = root
suffix = 0
while checkout.exists():
    status = sp.run(["git", "-C", str(checkout), "status", "--porcelain"], text=True, capture_output=True)
    if status.returncode == 0 and not status.stdout and (checkout / "colab_t4/experiments.py").is_file():
        found = sp.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if found == rev:
            break
    suffix += 1
    checkout = root.with_name(f"{root.name}-{suffix}")
if not checkout.exists():
    sp.run(["git", "-C", str(base), "worktree", "add", "--detach", str(checkout), rev], check=True)

def kv_experiment(*args):
    return sp.run([sys.executable, "-u", "-m", "colab_t4.experiments", *args],
                  cwd=checkout, check=True)
```

Запускается новый Python-процесс, поэтому kernel Colab и его уже импортированные модули не мешают обновлению. Повторять старую подготовку окружения не нужно. Эксперименты запускают собственные воркеры и загружают кешированные веса в VRAM. Старый процесс с уже загруженной моделью передать им нельзя. Если он ещё работает, дождись завершения, чтобы освободить VRAM.

## Запуск

```python
# По желанию. Только проверка кеша и сборка изменённого C++ исполнителя.
kv_experiment("--prepare-only")

# Короткий сквозной запуск на границе SWA.
kv_experiment("--groups", "pipelines,architectures,matrix,numerics",
              "--lengths", "82,511,512,513", "--numerics-lengths", "82,513",
              "--repeats", "1", "--tokens", "16")

# Все группы на длинах до 4096. Полная матрица форматов и маршрутов.
kv_experiment("--full", "--architecture-all-formats")
```

| Задача | Аргументы `kv_experiment(...)` |
| --- | --- |
| Нативные и гибридный пайплайны | `"--groups", "pipelines", "--lengths", "82,512,4096"` |
| Только маршруты переноса | `"--groups", "architectures", "--routes", "direct,a,ab", "--lengths", "511,512,513"` |
| FP8 → FP8 и FP8 → Q8_0 | `"--groups", "matrix", "--sources", "fp8", "--targets", "fp8,q8_0"` |
| 100 переносов на 4096 с теми же воркерами | `"--groups", "stress", "--tokens", "16"` |
| Численная диагностика | `"--groups", "numerics", "--lengths", "82,512,513", "--numerics-lengths", "82,512,513"` |
| Сохранить сырые логиты и KV диагностики | Добавь `"--retain-diagnostics"` |
| Проверить длинные контексты | `"--groups", "matrix", "--extended", "--lengths", "8192,16384,32768", "--repeats", "1"` |
| Аудит CUDA, если установлен Nsight Systems | `"--groups", "architectures", "--lengths", "513", "--repeats", "3", "--profile"` |

`--full` включает пять групп. `--extended` без `--lengths` добавляет 8192, 16384 и 32768 к стандартным длинам. Допуск длинного запуска использует лимит позиций модели и оценку свободной VRAM. Для нестандартных путей передай `--trt-model` и `--gguf`. Если запрошенный формат не проходит официальный CUDA Flash Attention probe, результат отмечается как пропущенный с логом. Сбой отдельной группы воркеров не стирает завершённые строки.

Для диагностики долгого запроса добавь `--trt-progress`. Последний этап TRT сохраняется в `trt-*/request_progress.json`, последовательность этапов пишется в TRT-лог. Видны открытие IPC, продвижение по 512-токенным чанкам, синхронизация CUDA, запись KV и закрытие IPC. Запись этапов добавляет задержку, поэтому этот флаг предназначен для диагностики. Ожидание каждого ответа TRT на запрос ограничено 180 секундами по умолчанию. Его можно изменить через `--trt-request-timeout` в секундах. У загрузки модели отдельный таймаут.

TRT V2 по умолчанию рассчитывает квоту KV-пула в байтах по `--kv-pool-fraction`. Для контролируемого сравнения можно задать ограничение `--kv-pool-tokens`. В старом резидентном прогоне с контекстом 4352 оно равнялось 4864. При `--trt-progress` отказ V2 при подготовке или расширении кэша отмечается как `kv_admission_refused`. Отчёт воркера также фиксирует фактический лимит контекста, сообщённый менеджером.

Если часть запросов завершилась ошибкой или замеров нет, CLI возвращает код 2 после сохранения результатов. `status.json` содержит числа успешных, пропущенных и неудачных строк.

## Как читать метрики

- **Пайплайны.** Для FP16 сравниваются изолированные нативные прогоны, два нативных прогона при соседнем загруженном движке и гибрид при двух резидентных движках. У всех одинаковые входные token IDs, число шагов, размер порции prefill и нагрузка прогрева. В гибриде TRT выдаёт первый из `--tokens`, llama.cpp выдаёт остальные. TTFT берётся по первому наблюдаемому событию выдачи токена. Для гибрида отдельно есть задержка до первого токена llama.cpp от передачи и от начала запроса. Нативный и гибридный decode включают одинаковые `N−1` дополнительных токенов. Gemma4 исполняется с разными checkpoint-форматами, поэтому отдельные токены могут различаться. Таймер prefill TRT включает оригинальный model forward с CPU PLE, таймер llama.cpp включает обработку 512-токенных батчей с микробатчами 128. Очистка вне таймера запроса.
- **Маршруты.** A хранит плотно упакованный источник, B хранит целевой формат. Все варианты одного повтора читают одну и ту же таблицу живых страниц из одного prefill, пишут в один рабочий KV и меняют порядок от повтора к повтору. Дополнительный прогон проверяет хеши фактических байтов целевого KV, включая FP16. Он использует диагностическое считывание отдельно от замеров. Размеры промежуточных аллокаций указаны в запрошенных байтах CUDA. Перезапуск движков и время загрузки весов лежат вне сравнения.
- **Полоса.** `effective_conversion_gb_s` — сумма байт полезных данных источника и назначения, делённая на CUDA Event для фазы преобразования. Для одинаковых форматов эта фаза содержит D2D. Время маршрута включает все стадии, их число CUDA-кернелов, D2D-операций и байт D2D указано отдельно. CUDA Events могут включать паузы между постановками операций в stream. Счётчики фактического DRAM-трафика не снимаются.
- **FP8 и численная корректность.** TRT хранит E4M3FN с масштабом 1, SDPA в FP16. llama.cpp использует GGML F8_E4M3 с единичным масштабом. FP8 → FP8 проверяется как перенос байтов. Диагностика по умолчанию использует длины 82, 512, 513 и 4096 из выбранного набора. Сравнение логитов на фиксированном TRT-источнике показывает вклад целевого формата. Сравнение с референсом FP16 → FP16 включает влияние формата источника. Сравнения с нативными логитами и KV llama.cpp на том же формате включают влияние вычислений и весов между движками. Эквивалентность маршрутов вынесена в отдельный тест.
- **VRAM и стресс.** Пик — максимум наблюдений `nvidia-smi` по GPU с паузой опроса 50 мс и дополнительным чтением после запроса. Короткие пики могут быть пропущены. Стресс последовательно выполняет 100 запросов, чередует три последовательности и сверяет позиции, повторное использование страниц и результаты. Для первых и последних трёх запросов также проверяются хеши KV. D2H для хеширования идёт после CUDA Events, поэтому общий TTFT этих запросов исключён из сводки. Отчёт о памяти показывает изменение установившегося уровня и сигнал возможной утечки.
- **Nsight.** Аудит проверяет CUDA memcpy в NVTX-диапазонах переноса. D2H/H2D для сверки token IDs и диагностических хешей отмечаются отдельно. Операции CPU PLE происходят в prefill, вне диапазонов конвертера. При отсутствии Nsight эксперимент продолжится с флагом `unverified`.

## Результаты и прерванный прогон

Каждая завершённая строка сохраняется в `measurements.jsonl` с `fsync`. После запуска создаются `timings.csv`, `summary.json` и ZIP. Чтобы сохранить частичные результаты даже при потере виртуальной машины, укажи постоянную папку через `--output-root`, например каталог уже подключённого Google Drive. По умолчанию результаты лежат в разделе `runs` каталога состояния текущего Colab.

Частичный прогон можно упаковать вручную из новой ячейки, пока папка доступна:

```python
run_dir = "/content/kv-cache-bridge-state/runs/ВРЕМЯ_ИЗ_СТРОКИ_OUTPUT"
cmd = "from pathlib import Path; from colab_t4.experiments import archive_run, summarize_run; import sys; p = Path(sys.argv[1]); summarize_run(p); print(archive_run(p))"
archive = sp.check_output([sys.executable, "-c", cmd, run_dir], cwd=checkout, text=True).strip()
from google.colab import files
files.download(archive)
```

## Нагрузочный тест continuous batching

В [ноутбуке L4](https://colab.research.google.com/github/Ferraronp/kv-cache-bridge/blob/l4-single-pass-prefill/notebooks/Gemma4_L4_Resident_FP8.ipynb) запусти **Continuous batching on L4**. По умолчанию каждый из трёх пайплайнов принимает запросы 300 секунд:

- `trt-pruned` использует оптимизацию KV-shared слоёв и непрерывную очередь PyExecutor V2.
- `llama` пополняет освободившиеся слоты и планирует prefill и decode вместе.
- `hybrid-kv-only` считает префиксы в TRT и размещает FP16 KV через CUDA IPC в независимых слотах llama.cpp. Запрос переходит в decode сразу после передачи, пока TRT обрабатывает оставшиеся префиксы. Последний токен промпта и первый токен ответа вычисляет llama.cpp.

Генератор подаёт запросы из повторяемого набора, по умолчанию это промпты 512/1024/2048/4096 и ответы 16/32/64/128 токенов. EOS игнорируется. Поступление ограничено свободными слотами, глобальными и локальными страницами TRT и числом KV-ячеек llama.cpp. Очередь может пропустить вперёд короткий запрос с ограниченным числом обходов длинного. `CONT_LIVE_TOKENS = 0` использует доступную ёмкость каждого движка. Положительное значение задаёт общий потолок для сравнения при одинаковом бюджете токенов. `CONT_STEP_TOKENS` задаёт верхний предел на токены в одном forward. `CONT_MAX_SLOTS` ограничивает число живых запросов. Для одиночного TRT по умолчанию отводится 45% свободной памяти под его KV-пул, для гибрида — 25%, чтобы оставить место llama.cpp. Фактическая ёмкость сохраняется в сводке.

Загрузка моделей, сборка раннера, диагностический запуск и прогрев не входят в 300 секунд. После отсечки новые запросы не принимаются. Оставшимся дают до `CONT_DRAIN_SECONDS` секунд, и их результаты после отсечки записываются отдельно. Для короткой проверки можно задать `CONT_SECONDS = 30`.

Сводка `continuous-bench/<timestamp>/summary.json` содержит запросы/с, throughput входных и выходных токенов, TTFT, интервал между токенами, полную задержку, объём передачи KV и пик VRAM. Входные токены засчитываются за промпты, которые успели выдать первый выходной токен. Частичные выходы засчитываются по токенам, пришедшим до отсечки, завершённые запросы считаются отдельно. Записывается распределение завершений по длинам, число приёмов при активном decode, смешанные forward и число шагов llama.cpp при активном TRT prefill. Последний счётчик показывает прогресс двух стадий на одном GPU. Выходные token IDs, время запросов и статусы сохраняются в `<pipeline>-requests.jsonl`.

Для прямого прогона из CLI:

```bash
python -u -m colab_t4.continuous_bench --seconds 300 --prepare-missing
```
