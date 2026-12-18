# libkepler — проект библиотеки

Статус: этапы 0–1 сделаны, часть этапа 2 — в работе. `libkepler.so`/`.a`,
`kepler.h`, header-only `kepler.hpp`, разрез модель/сессия, Python- и
C++-биндинги уже в дереве. Актуальные команды и замеры — в `README.md` и
`docs/history.md`. Ниже сохранён исходный план: он объясняет решения, но не
означает, что кода ещё нет.

## Зачем

Сейчас `kepler-llm` — приложение: `tools/chat`, `tools/serve` и тесты сами
собирают `Runtime` из `runtime.h`. Этот API уже почти библиотечный
(`rt_new`, `rt_encode`, `rt_prefill`, `rt_sample`, `rt_snapshot`), но задача
шире, чем «встроить в другой процесс»: **движок должен расти и запускаться
на разных картах**, а не только на GT 740M. Для этого нужна библиотека с
внутренней границей между ядром, бэкендом и клиентами.

Что мешало на старте (пункты 1, 2 и 5 с тех пор закрыты — см. этапы ниже):

1. Нет стабильной границы: заголовки `model.h`, `gpu_model.h`, `gpu.h`
   лежат рядом и тянут внутренние структуры.
2. `Runtime` — это одновременно модель и сессия. Второй чат в том же
   процессе не может переиспользовать веса.
3. PTX генерируется на build-машине под один SM (`$(SM)`,
   `tools/detect_sm.py`), поэтому готовый бинарник привязан к этой карте.
4. `include/launch_plan.h` измерен на Kepler и не масштабируется на другие
   карты; планировщик VRAM знает про 2 ГБ (теперь это исправлено: резерв
   считается от объёма карты).
5. `src/gpu.c` хранит глобальные контекст, stream, слоты графов и scratch.

## Что уже готово

- `include/runtime.h`: opaque `Runtime`, токенизация, prefill, сэмплер,
  snapshot/restore, chat-template, эмбеддинги.
- `include/sampler.h`: параметры и `sp_sample` без глобального состояния.
- `include/gguf.h`, `qfmt.h`: загрузка и раскладка весов.
- CPU- и GPU-путь с частичным оффлоадом, один код на оба.
- Interleaved mrope (`rope_sections`, тройка `(t,h,w)`) в CPU- и GPU-attention,
  включая embedding-входы изображений и разбиение слоёв по нескольким GPU.

## Главный разрез: модель / сессия / устройство

Раньше `QwGpu` (`include/gpu_model.h`) держал в одной структуре веса
(`wqkv`, `wq`, `ffn_*`, `tok_embd`, `out_head`, нормы, rope), состояние
последовательности (KV-кэш, `gdn_state`, `d_conv_state`), scratch на
токен (`d_x`, `d_qkv`, `d_logits`, argmax), CUDA-graph и позицию.
Теперь это два типа: `QwGpu` — только веса и конфигурация, `QwGpuState` —
всё per-session (KV/рекуррентное состояние, scores, `d_pos`, scratch,
графы). Плюс `src/gpu.c` всё ещё хранит глобальные контекст, stream и
`g_x`/`g_y`.

Для библиотеки нужно три объекта:

| объект | что внутри | время жизни |
|---|---|---|
| `kl_device` | CUcontext, stream, кэш модулей, общий scratch, mutex | процесс |
| `kl_model` | mmap GGUF, hparams, веса host/device, rope; immutable, refcount | долго, общий |
| `kl_session` | KV, GDN/conv state, история, RNG, logits, per-session scratch | один диалог |

Это не косметика: без разреза `QwGpu` нельзя открыть вторую сессию, не
скопировав все веса в VRAM (на 2 ГБ это сразу отказ).

## Рост под другие карты

Половина уже есть: `tools/detect_sm.py` спрашивает
`cuDeviceGetAttribute`, `kernels/arch.py` выбирает версию PTX, Makefile
генерирует ядра под `$(SM)`. Но это **build-time** выбор: один бинарник
собран под одну карту. Чтобы одна сборка работала на разных картах, нужны
три слоя.

### 1. `kl_backend` и `kl_caps`

`kl_device` не должен знать про CUDA напрямую. У него есть бэкенд:

```c
typedef struct kl_backend {
    const char *name;
    int  (*init)(kl_device *d, const kl_device_opts *o, kl_error *e);
    void (*shutdown)(kl_device *d);
    int  (*mem_alloc)(kl_device *d, size_t n, kl_ptr *out);
    void (*mem_free)(kl_device *d, kl_ptr p);
    int  (*mem_h2d)(kl_device *d, const void *src, kl_ptr dst, size_t n);
    int  (*mem_d2h)(kl_device *d, void *dst, kl_ptr src, size_t n);
    int  (*mem_d2d)(kl_device *d, kl_ptr dst, kl_ptr src, size_t n);
    int  (*module_load)(kl_device *d, const void *ptx, size_t n, kl_module *out);
    int  (*launch)(kl_device *d, kl_module *m, const kl_launch *l);
    int  (*sync)(kl_device *d);
    int  (*graph_begin)(kl_device *d);
    int  (*graph_end)(kl_device *d, kl_graph *out);
    int  (*graph_launch)(kl_device *d, kl_graph *g);
    int  (*info)(kl_device *d, kl_caps *out);
} kl_backend;
```

`kl_caps` — то, что нельзя зашивать в код: `sm`, `name`, `vram_total`,
`vram_free`, `bandwidth`, `max_threads`, `shared_mem`, `has_graph`,
`has_fp16`, `has_dp4a`, `unified_addr`, `driver_version`.

CUDA-бэкенд — первый; CPU-бэкенд — второй (он уже есть в `forward_cpu.c`,
но вызывается напрямую). Будущие Vulkan/OpenCL/ROCm подключаются сюда же,
без правок модели и сэмплера.

Первый шаг уже в дереве: все вызовы CUDA driver API в `src/gpu.c` идут
через таблицу `GpuDriver` (`include/gpu_driver.h`), которую `load_driver()`
заполняет из `libcuda.so.1`. `gpu_caps_from_driver()` считает `GpuCaps` по
переданной таблице, поэтому `tests/test_gpu_driver` подставляет фейковый
драйвер без карты и CUDA: sm/SM, лимиты блока, версия драйвера, ПСП,
fp16/dp4a/unified, graph-флаги, отсутствующие символы и ошибки `cuInit`.
Следующий уровень — `KlDeviceOps` (`include/kl_device.h`,
`src/kl_device.c`): память (`mem_alloc`/`mem_free`, pinned
`host_alloc`/`host_free`, `h2d`/`d2h`/`d2d`, асинхронные копии), модули
(`module_load`/`module_fn`), запуск ядра, атрибуты функции, синхронизация
контекста и потока, потоки и захваченные графы, события замера времени. `src/gpu.c` выполняет эти операции
только через таблицу (напрямую в `GpuDriver` остались инициализация,
перечисление устройств, `cuMemGetInfo` и диагностический линтер PTX);
`tests/test_kl_device` гоняет их на фейковом `GpuDriver`. Осталось: фейковый GPU-бэкенд, который считает без CUDA, и
CPU-бэкенд за тем же интерфейсом.

### 2. Наборы ядер под несколько SM — сделано

`make` по-прежнему кладёт локальный пакет в `kernels/`. Дополнительно:

```sh
make kernel-packs SM_PACKS="30 50 61 75 86"
```

пишет `kernels/sm_<N>/` (те же файлы, что и базовый пакет, плюс `ops.ptx`).
В рантайме `kllm_kernels_dir()` берёт `gpu_device_caps()` и идёт по списку
SM вниз: выбирает первый **существующий** пакет `sm_<N> <= sm` карты (PTX
forward-compatible), а если ни одного нет — плоский `kernels/`. Поэтому
карта новее самого нового установленного пакета всё равно получает
ближайший старый, а не базовый. Версия PTX берётся из release notes
(`kernels/arch.py`): 7.0 для sm_80, 7.1 для sm_86, 7.4 для sm_87, 7.8 для
sm_89/90, 8.6 для sm_100/101, 8.7 для sm_120, 8.8 для sm_103/sm_121. `$KLLM_KERNELS` по-прежнему задаёт каталог
явно и пакеты не применяет; `$KLLM_SM_PACK` форсирует номер, а
`$KLLM_KERNELS_DEBUG=1` печатает выбор. `make lint-packs SM_PACKS="..."`
прогоняет каждый пакет через драйвер (на карте, которая умеет его SM).
`make install` и `make dist` копируют все существующие `kernels/sm_*`
рядом с плоским пакетом, так что установленная библиотека сама выберет
пакет под карту пользователя.

Ограничение — драйвер: новые драйверы уже не поддерживают sm_30, так что
«все карты» = все, что
поддерживает установленный драйвер.

### 3. Launch plan и планировщик под карту

`launch_plan.h` — замеры на Kepler. Для других карт:

- таблица `(fmt, M, K) -> (R,W)` на каждый arch family, с дефолтом;
- опциональный autotune только для мелких shape (большая LM-голова на
  2 ГБ не влезает в модули, это уже описано в `launch_plan.h`);
- кэш `~/.cache/kepler/autotune-<gpu>-<driver>-<sm>.json`;
- `reserve_mb` теперь 0 = auto: `clamp(5% VRAM, 64 MB, 512 MB)`;
- `pick_il0`/`pick_core_plan` уже считают точные байты и получают один
  снимок свободной/полной VRAM на загрузку (`kc_plan_budget`), а не
  опрашивают драйвер на каждый вариант сплита.

CPU-часть: по умолчанию сборка с `-msse4.1` (любой x86-64 с Nehalem).
`make baseline` теперь действительно собирает с `-msse2`: функции с
intrinsics помечены `target("sse4.1")`, а `qf_host_simd()` через
`__builtin_cpu_supports` на машине без SSE4.1/SSSE3 выключает int8- и
fused-dot SIMD-пути, оставляя скалярный. `KLLM_CPU_NO_SIMD=1` форсирует
этот путь для тестов. `make avx` — опциональная AVX-сборка (на эталонном
Ivy Bridge выигрыша нет).

## API (реализовано в `kepler.h`)

```c
typedef enum {
    KL_OK = 0, KL_EINVAL, KL_ENOENT, KL_ENOMEM,
    KL_EGPU, KL_EIO, KL_ECTX, KL_EUNSUPPORTED,
    KL_ECANCELED, KL_ETIMEDOUT
} kl_status;

typedef struct {
    int index, sm, n_sm, has_graphs;
    char name[128];
    unsigned long long vram_total, vram_free;
} kl_device_info;
kl_status kl_device_query(int index, kl_device_info *out, kl_error *err);
int       kl_device_count(void);
// index — индекс CUDA-устройства; перечисляются все установленные карты,
// контекст не создаётся. $KLLM_DEVICE выбирает, какую карту ведёт процесс
// (по умолчанию 0). vram_free/has_graphs заполняются только для неё;
// несуществующий индекс — KL_ENOENT. Один процесс по-прежнему ведёт одну
// карту, но может сообщить о всех.

typedef struct {
    int index, sm, n_sm;
    int has_graph, has_fp16, has_dp4a, unified_addr;
    int max_threads, shared_mem, driver_version;
    unsigned long long vram_total, vram_free, bandwidth;
    char name[128];
} kl_caps;
kl_status kl_device_caps(int index, kl_caps *out, kl_error *err);
// То же, что kl_device_query(), плюс поля для планировщика: лимиты блока,
// версия драйвера, оценка ПСП (clock × bus × 2) и флаги fp16/dp4a/unified
// addressing. Чего драйвер не отдаёт — 0; отсутствие CUDA — KL_EGPU,
// несуществующий индекс — KL_ENOENT.

typedef struct { size_t struct_size; int use_gpu, n_gpu_layers, n_ctx; } kl_model_opts;
typedef struct { size_t struct_size; int n_ctx, n_threads, kv_k, kv_v; } kl_session_opts;
// struct_size = sizeof(...); 0 — zero-initialised struct API 1. Заполняйте
// через *_opts_default(), тогда новые поля в будущем не сломают вызов.

void kl_model_opts_default(kl_model_opts *o);    // GPU on, auto split, auto ctx
void kl_session_opts_default(kl_session_opts *o);

kl_status kl_model_load(const char *path, const kl_model_opts *opt,
                        kl_model **out, kl_error *err);
void      kl_model_ref(kl_model *m);
void      kl_model_unref(kl_model *m);
int       kl_model_n_layer(const kl_model *m);
int       kl_model_n_ctx(const kl_model *m);
int       kl_model_n_vocab(const kl_model *m);
int       kl_model_on_gpu(const kl_model *m);
size_t    kl_model_state_bytes(const kl_model *m, const kl_session_opts *o);

kl_status kl_session_new(kl_model *m, const kl_session_opts *o,
                         kl_session **out, kl_error *err);
void      kl_session_free(kl_session *s);
kl_status kl_session_reset(kl_session *s);

kl_status kl_encode(kl_session *s, const char *text, int *ids, int cap, int *n);
kl_status kl_prefill(kl_session *s, const int *ids, int n);
kl_status kl_feed(kl_session *s, int token);
kl_status kl_sample(kl_session *s, const SampleParams *p, int *token);
const float *kl_logits(kl_session *s);

// Потоковая выдача: callback получает id/кусок текста и может остановить.
typedef int (*kl_token_fn)(void *ud, int id, const char *piece, int stop);
kl_status kl_generate(kl_session *s, const int *prompt, int n,
                      const SampleParams *p, kl_token_fn fn, void *ud);
// Кооперативная отмена/таймаут: проверяются между токенами (включая
// момент сразу после prefill). cancel() можно звать из другого потока или
// из callback; флаг сбрасывается в начале следующего kl_generate().
// Таймаут <= 0 выключает дедлайн. Статусы: KL_ECANCELED, KL_ETIMEDOUT.
void kl_session_cancel(kl_session *s);
void kl_session_set_timeout(kl_session *s, int timeout_ms);

int         kl_session_n_ctx(const kl_session *s);
int         kl_session_pos(const kl_session *s);
// Чем считается forward: "cpu" (веса на CPU), "cuda" (все слои на GPU)
// или "hybrid" (первые il0 слоёв на CPU, остальные на GPU). Для пустого
// указателя — "none". Бэкенд выбирается один раз при создании сессии и
// дальше не меняется.
const char *kl_session_backend(const kl_session *s);
```

### Удалённые модели в `tools/chat` (не часть `kl_*`)

Библиотечный API выше остаётся локальным: `kl_model` / `kl_session` грузят
GGUF и считают токены сами. Уровень чата дополнительно умеет удалённые
бэкенды через `include/remote.h` / `src/remote.c`: `llama://host:port` говорит
с llama.cpp по `/props`, `/tokenize`, `/completion`, а `cloud://MODEL` — с
OpenAI-совместимым шлюзом OFM по `/v1/models` и `/v1/chat/completions` (SSE).
В обоих случаях чат оставляет себе промпт, историю, инструменты и UI, а
движок только выдаёт токены; `remote_set_history()` заменяет переотправляемый
транскрипт, `remote_token_count()` считает его, `remote_generate()` потоково
возвращает текст. Для `cloud://` адрес и ключ берутся из
`KEPLER_CLOUD_URL` / `KEPLER_CLOUD_KEY` или из `forwardKey` OFM, контекст — из
каталога OFM. `remote_scan()` отдаёт облачные ID вместе с движками и
используется пикером чата и командой `/models`. KV-снимки и `/resume` для
удалённых моделей недоступны.

Правила:

- ошибка — код + `kl_error { int code; char msg[256]; }`, без глобального
  `gpu_last_error()`; `msg` можно не заполнять (`NULL`);
- forward идёт через backend-таблицу (`cpu` / `cuda` / `hybrid`), поэтому
  `kl_session_backend()` показывает, что реально считает токены; сырые
  вызовы CUDA ниже неё спрятаны за `GpuDriver`;
- `kl_model` потокобезопасен после загрузки (только refcount); сессии
  держат ссылку на модель, поэтому `unref` не освобождает её под ними;
- одновременные вызовы `kl_model_load()` сериализуются: движок получает
  `use_gpu`/`n_gpu_layers` через env и делит один GPU-контекст;
- `kl_session` — один поток на сессию снаружи; разные сессии одной модели
  можно вести из разных потоков;
- `kl_generate()` захватывает слот устройства модели: вызовы разных сессий
  выполняются по очереди в порядке прихода (`KlQueue` в `src/kl_queue.c`),
  ожидание учитывает `kl_session_set_timeout()`/`kl_session_cancel()` и
  возвращает `KL_ETIMEDOUT`/`KL_ECANCELED`, не трогая состояние сессии;
- низкоуровневые `kl_prefill()`/`kl_feed()`/`kl_sample()` очередь не берут:
  их нельзя смешивать с одновременным `kl_generate()` на той же модели;
- никаких `exit()`/`abort()` из библиотеки;
- `fork()` после `kl_model_load` не поддерживается (CUDA-контекст).

- `kl_session_opts.n_ctx` может быть 0 (контекст модели) или меньше него:
  у сессии свои KV и score-буферы, а таблица RoPE общая и покрывает любой
  меньший контекст. Значение больше контекста модели даёт `KL_ECTX`.
  `n_threads`, `kv_k`, `kv_v` зарезервированы.

## Этапы

### 0. Ядро как библиотека — сделано

`libkepler.so`/`.a`, `kepler.h` (типизированный API поверх движка) плюс
`runtime.h`/`sampler.h` для низкоуровневого доступа и header-only
`kepler.hpp` (C++17 RAII), `make lib`, `kepler.pc`, установка в `PREFIX`.

```sh
make lib                       # lib/libkepler.{so,a}, lib/pkgconfig/kepler.pc
make smoke                     # ctypes: смоук без модели
KLLM_MODEL=model.gguf make smoke   # ctypes: загрузить модель + две сессии
```

```c
#include <kepler.h>

kl_model_opts mo; kl_model_opts_default(&mo);
kl_model *m; kl_error err;
kl_model_load("model.gguf", &mo, &m, &err);

kl_session_opts so; kl_session_opts_default(&so);
kl_session *s; kl_session_new(m, &so, &s, &err);
kl_prefill(s, ids, n);
int tok; kl_sample(s, NULL, &tok);   // NULL => sp_defaults()
```

```sh
# встраивание в другой проект
cc $(pkg-config --cflags kepler) app.c $(pkg-config --libs kepler)
```

```python
import ctypes
lib = ctypes.CDLL("libkepler.so")
lib.kepler_version.restype = ctypes.c_char_p
print(lib.kepler_version())
```

C++17: `kepler.hpp` — move-only `Model`/`Session`, ошибки бросаются как
`kepler::Error` с `kl_status` внутри.

```cpp
#include <kepler.hpp>

kepler::Model m("model.gguf");
kepler::Session s(m);
std::string out = s.generate(s.encode("The capital of France is"),
                             kepler::sample_params(0.0f), 16);
s.set_timeout(5000);                 // 0 — без дедлайна
s.cancel();                          // из другого потока или callback
kl_caps caps = kepler::device_caps(0);
size_t need = m.state_bytes();       // оценка памяти под сессию
```

Приёмка — `make test` (`tests/test_kepler_cpp`, CPU-only) и CI на обоих
сборках: обычной и `make baseline`.

Ядра ищутся в таком порядке: `$KLLM_KERNELS`, рядом с исполняемым файлом,
рядом с `libkepler.so` (через `dladdr`), затем дефолт `kernels`. Поэтому
установленная библиотека работает и из Python, и из чужого приложения без
`cd` в каталог сборки. `kepler.pc` переносимый (`${pcfiledir}`), так что
`make install PREFIX=...` не ломает пути.

### 1. Разрез модели и сессии — сделано (1a + 1b)

`rt_model_load()` грузит веса и токенизатор один раз, `rt_session_new()`
открывает сессию на этой модели, `rt_session_free()` закрывает её. Модель
переживает все свои сессии.

`QwGpu` (`include/gpu_model.h`) теперь **только веса и конфигурация**:
тензоры слоёв, нормы, rope, `kv_ktype/vtype`, `max_t`, `il0`, `core_mode`,
`ffn_all`, `full_ready`, `max_m/max_k`. Он не содержит KV, GDN/conv
state, scratch, позиции или графов. Состояние сессии — отдельный тип
`QwGpuState`: KV-кэш, `gdn_state`/`d_conv_state`, scores, split-K
scratch, `d_pos`, per-token scratch, `GpuGraphSet` и вычисленные по
контексту размеры (`max_t`, `attn_ng`, `kv_chunk/kv_nchunk`).

API: `qw_gpu_new*()` загружает только веса; каждая сессия вызывает
`qw_gpu_state_new(&m, g, n_ctx)`, `qw_gpu_state_reset(s, &m)` и
`qw_gpu_state_free(s)`. Forward-функции (`qw_forward_gpu*`,
`qw_forward_gpu_suffix*`, `qw_forward_gpu_hidden_batch`) принимают
`QwGpu *g` и `QwGpuState *s` раздельно; `alloc_state()` и
`free_weights()/free_state()` разнесены в `src/gpu_model.c`. Поэтому два
чата делят один набор весов в VRAM и имеют независимые KV/scratch/графы,
не копируя веса.

`RtModel.g` — weights-only шаблон; `Runtime.gs` — состояние сессии.
`rt_model_load()` проверяет, что под выбранный контекст влезает и
пробное состояние (`rt_gpu_new_layers/core`), а `session_new()` выделяет
своё. Snapshot/restore в `runtime.c` читают KV/рекуррентное состояние из
`QwGpuState`, а fingerprints/план — из `QwGpu`.

Тест `tests/test_sessions` грузит модель один раз, гоняет два разных
промпта с чередованием токенов и сверяет логиты с прогоном каждого промпта
в одиночку; затем `rt_reset` одной сессии и проверяет, что вторая не
сдвинулась. Результат — точное совпадение (`cos=1.0`).

Графы теперь тоже per-session: каждый `QwGpuState` несёт свой
`GpuGraphSet` (два слота — decode с головой и prefill без неё), узлы
захватывают указатели именно этой сессии. `gpu_graph_disable()`/
`gpu_graph_enable()` удалены, вторая сессия больше не роняет decode в
eager. `test_sessions` показывает два независимых набора графов при
`KLLM_GRAPH_DEBUG=1`.

Ограничения, которые остаются на потом:

- `kl_device` и глобальный `g_x/g_y` в `src/gpu.c` — следующий этап;
  `QwGpuState` уже отделён от весов.

### 2. Бэкенд и `kl_caps` (2–3 дня)

Сделано: `kl_device_count`/`kl_device_query` перечисляют все карты из
`cuDeviceGetAttribute`/`cuDeviceGetTotalMem` без создания контекста;
свободная VRAM и графы — для активной. Добавлен `kl_device_caps`/`kl_caps`
(лимиты блока, драйвер, оценка ПСП, fp16/dp4a/unified addressing) и
Python-обёртка `device_caps()`; планировщик и выбор сплита получают
снимок устройства и не знают про «2 ГБ». CUDA driver API вынесен за
таблицу `GpuDriver` (`gpu_driver.h`), `tests/test_gpu_driver` проверяет
`gpu_caps_from_driver()` на фейковом драйвере без GPU/CUDA.

Сделано дальше: forward больше не ветвится по `rt->g`/`il0` в каждом вызове —
сессия один раз выбирает таблицу `KlBackend` (`include/kl_backend.h`):
`cpu`, `cuda` или `hybrid`; `rt_feed`, prefill и image-embedding идут через
неё. Выбор виден снаружи: `kl_session_backend()`, Python `session.backend`,
C++ `Session::backend()`. `tests/test_backend` проверяет выбор без модели,
`tests/test_kl_cpu` грузит модель и гоняет две сессии, таймаут и отмену
целиком на CPU без видеокарты.

Сделано дальше: операции памяти (в т.ч. асинхронные копии), модулей,
запусков, атрибутов функций, событий и графов вынесены в таблицу
`KlDeviceOps` (`include/kl_device.h`) поверх `GpuDriver`; `gpu.c` ходит за
ними только туда, а `tests/test_kl_device` проверяет вызовы, ошибки и
отсутствующие символы на фейковом драйвере.

Сделано дальше (фундамент будущего супервизора и воркеров):
- `include/gpu_pool.h` — чистый журнал аренды VRAM по картам: бюджеты,
  резерв под контексты/фрагментацию, атомарная аренда группы ранков
  (`gpu_pool_lease`/`gpu_pool_lease_on`), запрет вытеснения занятой карты;
  `gpu_pool_scan()` в `src/gpu_inventory.c` заполняет журнал реальными
  устройствами через `gpu_device_count()`/`gpu_query_caps()`.
- `include/engine_rpc.h` — транспортный каркас протокола «супервизор ↔
  процесс-движок»: 24-байтовый little-endian заголовок с версией,
  `request_id`, флагами и длиной, ограничение payload, чтение/запись кадра
  поверх потока (Unix-сокет локально, TCP для удалённого узла). Формат
  кадра не зависит от выравнивания и порядка байт хоста; payload-команды
  (load/prefill/decode/cancel/snapshot) добавляются поверх него, тензоры
  через транспорт не передаются.
- `include/engine_worker.h` и `src/engine_worker.c` — серверная сторона
  протокола поверх `Runtime`: команды `LOAD/FREE/RESET/ENCODE/PREFILL/FEED/
  SAMPLE/GREEDY/PIECE/POS/IS_EOG/PING`, снимки (`SNAP_SAVE`/`SNAP_LOAD`) и
  потоковая генерация (`GENERATE`/`CANCEL`) с кодами ошибок в кадре, без
  передачи тензоров. `LOAD` поднимает модель и дефолтную сессию (id 1);
  `SESSION_NEW/USE/FREE` добавляют сессии на той же модели — веса и
  токенизатор одни, KV/рекуррентное состояние/история у каждой свои.
  `PARK name` кладёт снимок текущей сессии в RAM, `RESUME name` восстанавливает
  его в любой сессии той же модели (переиспользование общего префикса и
  парковка агента); записи вытесняются по LRU в пределах бюджета
  `KLLM_SNAP_CACHE_MB` (по умолчанию 256 МиБ), смена модели очищает кэш.
  `PREFILL_AUTO` сам выбирает самый длинный переиспользуемый префикс среди
  текущей сессии и parked-снимков, восстанавливает его и досчитывает только
  хвост, возвращая `cached`/`pos`.
  `tools/engine_worker --listen <unix-socket>` (или
  `--fd N` для сокета, унаследованного от супервизора) обслуживает одно
  подключение и выходит — это процесс-воркер супервизора.
- `include/engine_client.h` и `src/engine_client.c` — синхронный клиент
  воркера: подключение к Unix-сокету с ожиданием готовности, запрос/ответ
  с `request_id`, передача текста ошибки сервера, обёртки над load/free/
  reset/encode/prefill/feed/sample/greedy/piece/pos/is_eog и снимками
  (`SNAP_SAVE`/`SNAP_LOAD` в протоколе; `PING` для health-check).
- `tests/test_gpu_pool`, `tests/test_gpu_inventory`, `tests/test_engine_rpc`,
  `tests/test_engine_worker`, `tests/test_engine_client` покрывают политику,
  сканирование карты, кадрирование (включая обрывы потока и некорректные
  заголовки), реальную модель в отдельном процессе (жадный поток токенов
  воркера побайтово совпадает с `inproc`) и клиентский слой со снимками:
  восстановление состояния даёт те же следующие токены, ошибка загрузки
  снимка не портит сессию. Протокол также умеет потоковую генерацию:
  `GENERATE` шлёт кадры `TOKEN` с флагом `ERPC_F_MORE` и завершает поток
  `OK`/`CANCELLED`, а `CANCEL` (без отдельного ответа) опрашивается между
  токенами; `engine_client_generate()` отдаёт токены колбэку и умеет
  остановить поток по его запросу. `engine_client_session_new/use/free`
  управляют сессиями одного воркера; тест проверяет, что вторая сессия
  стартует с позиции 0, считает свой промпт, а состояние первой не меняется.
  `engine_client_park/resume/prefill_auto` покрывают парковку/восстановление
  префикса, в том числе в другой сессии, автоматическое переиспользование
  префикса с побайтово тем же продолжением и отказ при нулевом бюджете.
- `include/engine_proc.h` и `src/engine_proc.c` — жизненный цикл локального
  воркера: `engine_proc_spawn()` создаёт `socketpair`, форкает и `exec`-ает
  `engine_worker --fd 3`, ждёт `PING` с таймаутом и отдаёт `EngineClient` +
  pid; `engine_proc_stop()` закрывает сокет и добивает процесс
  (`SIGTERM`→`SIGKILL`). Форк делается до создания CUDA-контекста в
  родителе, поэтому память и GPU-состояние в ребёнка не копируются.
  `tests/test_engine_proc` проверяет спавн настоящего бинарника, загрузку
  модели, генерацию и корректное завершение.
- `include/engine_server.h` и `src/engine_server.c` — серверный слой на пуле
  воркеров для многих одновременных клиентов: запускает N процессов-реплик
  (модель грузится в каждый), слушает один Unix-сокет, на каждое соединение
  создаёт сессию на наименее загруженном воркере и маршрутизирует запросы,
  переписывая `request_id`. Команды владения моделью (`LOAD/FREE/SESSION_*`,
  дисковые снимки, `CANCEL` вне потока) с фронта отклоняются; `PING`,
  инференс, стриминг с отменой и `PARK/RESUME` работают. Запрос арендует
  воркер целиком, поэтому клиенты параллелятся между процессами-репликами
  (на 4×P102-100 это основной масштабируемый режим), а внутри воркера
  сериализуются. Это конкурентность, а не compute-batching: несколько
  последовательностей в одном forward требуют батчевых attention/KV-ядер.
  `tests/test_engine_server` поднимает сервер на двух репликах, гоняет двух
  одновременных клиентов (одинаковый детерминированный поток токенов, обе
  реплики задействованы), проверяет отказы владения, `CANCEL` через роутер
  и освобождение сессий при отключении.
  Размещение по GPU идёт через журнал аренды `GpuPool`: при
  `spread_devices=1` или `group_devices` сервер сканирует реальные карты
  (`gpu_pool_scan`, запас `gpu_headroom_mb`, по умолчанию 512 МБ) и до
  спавна резервирует VRAM. Обычная реплика арендует одну карту
  (`gpu_pool_lease`, best-fit; несколько реплик могут делить карту, пока
  хватает бюджета; `worker_vram_mb=0` оставляет прежний round-robin
  `i % ndev`), групповой воркер (`group_devices="0,1"`, повтор индекса —
  виртуальные слоты на одной карте) арендует весь список атомарно
  (`gpu_pool_lease_on`) и получает в дочернем процессе `KLLM_DEVICES` и
  необязательный `KLLM_SPLIT` через `engine_proc_spawn_cfg` — один
  процесс-воркер считает модель слоями на нескольких GPU. Повторные слоты
  на одной карте складывают свой резерв в её бюджет. Если аренда не удалась,
  уже запущенные воркеры останавливаются, их аренды освобождаются, сокет
  удаляется; остановка сервера также освобождает аренды. Хост без
  CUDA-карт для обычных реплик работает по-старому на CPU, а
  `group_devices` без карт даёт явную ошибку.
  `engine_server_worker_devices()`, `engine_server_gpu_count()` и
  `engine_server_leased_mb()` сообщают выданное размещение. Тест проверяет
  аренду реплик, отказ при нехватке бюджета, откат уже поднятого воркера и
  сокета, отказы неверной конфигурации и группового воркера на виртуальных
  слотах `0,0` (его жадные токены совпадают с репликами).
- `include/idle_gate.h` и `src/idle_gate.c` — `IdlePrewarmGate`: шлюз
  приоритета foreground для фонового прогрева. Запросы обрамляются
  `idle_gate_foreground_begin/end` (вложенность считается), шлюз открыт
  только после `quiet_ms` тишины без активных запросов; фоновый поток ждёт
  `idle_gate_wait()` (с таймаутом или без, просыпается по `idle_gate_stop`)
  либо проверяет `remaining_ms()`. В `tools/serve.c` шлюз управляет
  опциональным прогревом ASR/TTS/vision (`KLLM_PREWARM`, тишина
  `KLLM_PREWARM_IDLE_MS`, по умолчанию 5000 мс): один рабочий поток
  загружает движки только при пустой очереди, новый запрос сразу
  прерывает ожидание тишины, а на время запроса шлюз закрыт. Прогрев
  выключен по умолчанию; живая проверка: `KLLM_PREWARM=asr,tts,vision`
  поднял все три, а запрос во время окна тишины отложил прогрев до
  окончания запроса + `quiet_ms`. `tests/test_idle_gate` в `make test-fast`
  проверяет тишину, вложенный foreground, таймауты и `stop`.
- `include/kv_pool.h` и `src/kv_pool.c` — пул страниц paged KV для
  continuous batching: страницы фиксированного размера (`tokens_per_block ×
  row_bytes`), refcount-страницы, таблицы последовательностей (`kv_seq_*`):
  резерв/рост/усечение, `kv_seq_fork` с общими полными страницами и
  copy-on-write хвоста при усечении в общую страницу. `kv_pool_new()` держит
  CPU-арену, `kv_pool_new_gpu()` — одну device-арену (`gpu_mem_alloc`):
  fork/truncate делают device-to-device копии для CoW, `kv_pool_device_base`/
  `kv_pool_block_device` отдают адреса страниц для `attn_paged_*`, а
  `kv_pool_upload_block`/`kv_seq_upload_table` пишут страницу и строку
  таблицы страниц (u32) прямо в device-память. `tests/test_kv_pool` проверяет
  CPU-семантику (refcount, исчерпание пула, fork/truncate/COW);
  `tests/test_gpu_kv_pool` — device-семантику (CoW через D2D, изоляция
  страниц, таблицы) и сверяет f32/q8 paged attention, читающий K/V прямо из
  device-страниц без перезагрузки на каждый вызов, с CPU-эталоном
  (maxdiff ~2e-7, включая swish-гейт).
- `KLLM_PAGED=1` (фаза 1, opt-in): runtime переводит полный резидентный
  однокарточный q8/q8-план на страничный KV в `QwGpuState` (`kpool/vpool`,
  `kseq/vseq`, device-таблицы на слой; dense KV-буферы не выделяются).
  `KLLM_PAGED_F32=1` выбирает f32-строки для сверки. Новые prep-ядра
  `attn_prep_paged_f32`/`attn_prep_paged_q8` пишут K/V прямо в строку
  страницы по `d_pos`/таблице, чтение идёт `gpu_ops_attn_paged_f32/q8`
  при B=1; decode при `S->paged` работает eager без CUDA-графа. В фазе 1
  paged включается только для q8/q8 на полном резидентном плане: f16/q4/q6,
  partial offload, layer split и host streaming остаются dense с
  предупреждением `[paged] KLLM_PAGED ignored: ...`. На paged-сессии
  `KLLM_SPEC` игнорируется, `rt_snapshot()` возвращает NULL,
  `rt_restore()`/`rt_verify_draft()` отказывают, а `rt_kv_bytes_per_token()`
  считает страничную строку. `rt_paged_active()` сообщает выбранный режим.
  Учёт состояния `rt_model_state_bytes()` использует
  `qw_gpu_state_plan_bytes()` с фактическим `QwGpu`, поэтому fallback-план
  не получает paged-объём. `tests/test_gpu_paged_forward` проверяет prep-ядра
  без модели и живое совпадение dense/paged (q8 64 шага, f16/f32 16 шагов);
  `tests/test_paged_guards` — пересечения: q6/q4/f16-fallback, streamed/
  partial/split-план, spec/snapshot-отказы, две сессии на общем `RtModel` и
  учёт state bytes.
- `include/paged_attn.h` и `src/paged_attn.c` — точный CPU-эталон paged
  attention для батчевого декода: B запросов (по строке на последовательность),
  каждая читает K/V своей последовательности через таблицу страниц `KvSeq`
  (диапазон `0..qpos[b]`), поддержаны GQA (`n_head % n_kv_head == 0`).
  `tests/test_paged_attn` сверяет три последовательности (включая форк с
  общей страницей и усечением) с плотной эталонной реализацией; для q8
  страницы упакованы как `n_kv_head` f32-масштабов + `n_kv_head*head_dim`
  int8 (`paged_q8_row_bytes`/`paged_q8_pack_row`, `paged_attention_q8_cpu`).
- `kernels/attn_paged.py` (генерируется в `ops.ptx`, обёртка
  `gpu_ops_attn_paged_f32`) — paged-attention CUDA/PTX-ядро для f32 K/V:
  один warp на (последовательность, голова), выборка K/V по таблицам страниц
  (`ktable`/`vtable` u32 на последовательность и голова), GQA, общая
  раскладка `[q | gate]` и выходной гейт (sigmoid/swish). Скоре-буфер
  `[B][nhead][max_t]`, до 256 измерений головы. `tests/test_paged_attn_gpu`
  запускает три последовательности (одна — форк с общей страницей) одним
  запуском и сверяет с `paged_attention_cpu` (maxdiff ~2e-7) и swish-гейт.
  `attn_paged_q8` (обёртка `gpu_ops_attn_paged_q8`) — то же ядро для
  упакованных q8-страниц (масштабы на голову + int8), сверяется с
  `paged_attention_q8_cpu` (maxdiff ~2e-7) и swish-гейт.
- `rt_verify_draft()` в `src/runtime.c` — жадная проверка спекулятивного
  черновика: на батчевом GPU-пути `qw_forward_gpu_hidden_batch` прогоняет k
  токенов за один батч, считает финальную норму и прогоняет LM-head блоками
  до 8 строк через `gpu_gemv_b_dev` (один проход по весам на блок; 8 —
  максимум батчевых SMEM-ядер q4k/q5k/q6k, для остальных форматов честный
  fallback на построчные запуски), затем сравнивает argmax со следующим
  токеном черновика; на CPU/гибриде последовательный fallback через
  `rt_feed`. Полное совпадение оставляет состояние после k токенов, частичное
  — откатывает `RtSnap`, досчитывает принятый префикс через `rt_prefill` и
  возвращает бонусный токен; промах по первому токену не меняет состояние
  вообще. `tests/test_specdecode` (в `make test`) проверяет оба пути на живой
  модели: полное принятие, частичное с откатом и совпадением истории/позиции,
  промах первого токена, длину 1 и черновик из 17 токенов (переход через
  границу блока LM-head).
- N-граммный speculative-цикл (`KLLM_SPEC=ngram`, `src/runtime.c`): сессия
  держит `NgramIndex` (контекст `KLLM_SPEC_CTX` = 4, 2..8; длина черновика
  `KLLM_SPEC_K` = 8, 1..32; значение `1` включает так же, как `ngram`) и учит
  переходы из истории. `rt_greedy()` при готовом шаге предлагает черновик
  после суффикса истории, отсекает EOG-токены, дешёво сверяет первый токен с
  текущим argmax и при совпадении вызывает `rt_verify_draft`; принятый
  префикс сразу дописывается в состояние/историю, а `rt_greedy()`/`rt_feed()`
  отдают его по токену (подтверждающий `rt_feed` — no-op). Снимок состояния
  до проверки остаётся до подтверждения всей пачки: если вызывающий код
  остановился раньше (EOG, стоп-строка, лимит, отмена) или подал другой
  токен, не подтверждённый хвост лениво откатывается (`rt_restore` +
  `rt_prefill` подтверждённых), поэтому `rt_pos()`, `rt_hist()`, снимки и
  состояние совпадают с обычным жадным прогоном. `rt_sample()` с чисто
  жадными параметрами (`temp<=0`, без bias и repeat-штрафа) идёт тем же
  путём. Счётчики — `rt_spec_stats()` (`steps/drafted/accepted`),
  `rt_spec_active()`. `tests/test_specloop` (в `make test`) на GPU и CPU
  сверяет поток токенов, историю/позицию и следующий токен с эталоном,
  проверяет реальное принятие черновиков, раннюю остановку со снимком,
  подмену токена и путь `rt_sample`; на фикстуре с повторяющимся промптом
  GPU-прогон 24 токенов: 3 проверки, принято 24/24, ~735 мс против ~1185 мс
  без speculation. Дальше — MTP-верификация и авто-включение по профилю.
- `src/gpu_stream.c` (+ поля `QwGpu`/`QwGpuLayer` в `include/gpu_model.h`) —
  host-RAM streaming слоёв: `qw_gpu_new_stream(m, max_t, resident_layers)`
  держит слои `[0, resident)` резидентно в VRAM, а большие матрицы слоёв
  `[resident, n_layer)` пакует в pinned host slab в том же байтовом формате,
  что читают ядра (`gpu_tensor_sbytes/qbytes/pack_host` в `gpu.c`), и
  копирует в один из двух VRAM-слотов. Копи-стрим (`cuStreamWaitEvent` +
  события `ready`/`used`, новые точки в `GpuDriver`/`KlDeviceOps`) перекрывает
  копию следующего слоя с вычислением текущего; нормы и мелкие f32-векторы
  остаются резидентами. Слой-стриминг отключает CUDA-графы (eager), хуки
  `qw_gpu_stream_pass_begin/layer_begin/layer_end` стоят в decode и
  prefill-циклах, при сбое prefetch есть синхронный fallback на compute-стриме.
  В рантайме включается `KLLM_STREAM=<resident layers>` (все слои считает
  GPU; отчёт `rt_gpu_weight_bytes` учитывает resident-слои + 2 слота) или
  выбирается автоматически, когда полный набор слоёв не влезает в VRAM:
  `src/host_budget.c` читает `MemAvailable`, вычитает запас
  (`KLLM_HOST_RESERVE_MB`, по умолчанию 128 МБ) и уже закреплённое, а
  `qw_gpu_stream_layer_bytes()` даёт точный размер pinned-slab каждого слоя
  (совпадает с `qw_gpu_stream_pack_layer()`, проверяется
  `tests/test_stream`). Планировщик берёт максимальный resident-префикс,
  который влезает и в VRAM (`qw_gpu_layer_bytes` + `qw_gpu_shared_bytes` +
  2 слота), и в host-бюджет (`host_budget_stream_plan` в
  `tests/test_host_budget`); при нехватке RAM/VRAM остаётся обычный
  CPU/GPU-сплит. Явный `KLLM_STREAM=N` всегда важнее авто-выбора,
  `KLLM_NO_STREAM=1` его отключает, `KLLM_HOST_BUDGET_MB` подменяет
  чтение `MemAvailable` (для тестов/ручной настройки). На Qwen3.5-4B
  ctx 512 авто-план выбрал 12 резидентных слоёв и 20 streamed (1.6 ГБ
  pinned), токены совпали с явным `KLLM_STREAM=12` бит-в-бит.
  `tests/test_stream` (в `make test`) сравнивает streamed-хендл с полностью
  резидентным: логиты после батчевого prefill и декода бит-в-бит совпадают
  (maxdiff 0) для half-resident и all-streamed режимов, проверяет реальные
  копии/слоты/host-slabs, а также end-to-end greedy-продолжение через
  `KLLM_STREAM=12`. В `qw_gpu_free` заодно освобождаются `wq`/`wk` dense-слоёв
  (раньше они терялись при выгрузке dense-модели).
- `tools/budget` дополнительно печатает pre-flight бюджет VRAM по реальным
  картам (`qw_gpu_*` размеры + `gpu_pool_scan`, запас 512 МБ): общие буферы,
  все слои, состояние сессии на ctx 1k/4k/16k и вердикт FITS/NO FIT с
  причиной (одному слою не хватает или возможна частичная выгрузка).

- **Layer split / pipeline по нескольким GPU (`src/gpu_split.c`,
  `include/gpu_split.h`, `gpu_slot_*` в `src/gpu.c`):** процесс ведёт до
  `GPU_MAX_SLOTS` независимых CUDA-контекстов (по слоту на устройство).
  Каждый слот хранит свои потоки/события, кэши ядер, shape-правила и
  scratch (`GpuSlot`), а текущий слот/контекст потока — thread-local
  (`gpu_slot_select`, `qw_gpu_select`); `QwGpu` получил диапазон слоёв
  `[il0, il1)`, `dev_slot` и `has_head`, `QwGpuState` — только состояние
  своих слоёв и свой `BatchBuf` (`gpu_bb_slot`), чтобы стадии на разных
  потоках не делили scratch. `KLLM_DEVICES=0,1,...` (повтор индекса
  разрешён — виртуальные слоты на одной карте) создаёт стадии;
  `KLLM_SPLIT=a,b` задаёт явные границы, иначе планировщик раскладывает
  слои пропорционально доступной VRAM слотов (учитывая общие буферы
  стадии, LM-голову только на последней и KV/рекуррентное состояние;
  подходит для карт разной ёмкости). Декод идёт последовательно по
  стадиям (`gpu_split_step`), prefill — чанками; при `n > 64` и батчевом
  пути стадий включается конвейер: стадия 0 считает чанк и кладёт
  hidden-state в pinned host ring, воркер-поток следующей стадии (со своим
  `gpu_slot_select`) забирает его через второй слот кольца, пока стадия 0
  считает следующий чанк (идея и dual-GPU прототип — `flamesugar`, PR #7;
  здесь обобщено на N стадий и per-slot контексты). `KLLM_NOPIPE=1`
  выключает конвейер для A/B. Каждая сессия держит свои `QwGpuState` на
  стадию; снимок `RtSnap` согласованно сохраняет/восстанавливает срезы
  KV/рекуррентного состояния всех стадий + логиты последней (дисковый
  формат v2, v1 для одиночной карты/CPU не изменился). `tests/test_split`
  поднимает 3 виртуальных слота на device 0 (`[0,8)[8,16)[16,24)`):
  batched prefill 130 токенов (конвейер) и декод логитов/скрытых
  состояний/embed бит-в-бит равны резидентному прогону (maxdiff 0),
  жадные токены через `KLLM_DEVICES/KLLM_SPLIT` совпадают, снимок
  сохраняется/читается с диска и продолжает тот же поток токенов.
  Живые проверки: одиночная карта и `KLLM_DEVICES=0,0 KLLM_SPLIT=12`
  (в т.ч. с `KLLM_SPEC=ngram`) отвечают одинаково.
  `engine_server` использует этот путь для групповых воркеров
  (`EngineServerConfig.group_devices`, аренда всех карт группы через
  `GpuPool`), а обычные реплики (`spread_devices`) масштабируют число
  клиентов.

Осталось: фейковый GPU-бэкенд, который считает без CUDA (таблица бэкендов
пока вызывает существующие `qw_forward_*`).

### 3. Наборы ядер под несколько SM — сделано

```sh
make kernel-packs SM_PACKS="30 50 61 75 86"
```

`kernels/sm_<N>/`, выбор по SM карты (ближайший **существующий** меньший),
`KLLM_SM_PACK` для форсирования; `make install`/`make dist` копируют все
пакеты. `make lint-packs SM_PACKS="..."` JIT-ит каждый, но нужна карта,
которая умеет соответствующий SM. Если пакетов нет — плоский `kernels/`.

### 4. Launch plan и планировщик под карту

Сделано: `reserve_mb = 0` (auto) = `clamp(5% VRAM, 64 MB, 512 MB)`;
планировщик получает снимок устройства один раз (`kc_plan_budget`), а не
опрашивает драйвер на каждый вариант сплита; строки `include/launch_plan.h`
привязаны к SM карты и применяются только на своей архитектуре (сейчас
измерена `sm_30`; на других — per-format дефолты, `KLLM_LAUNCH_PLAN=on`
форсирует Kepler-числа, `off` отключает встроенную таблицу); autotune-кэш
`~/.cache/kepler/autotune-<gpu>-<driver>-<sm>.json` (или
`KLLM_AUTOTUNE_FILE`) загружается поверх таблицы и проверяется по `sm` и
версии драйвера, `KLLM_AUTOTUNE=off` его выключает. Кэш пишет
`tools/sweep_model MODEL --write-cache` (полный замер `(fmt,M,K) -> (R,W)`
на реальной карте); при несовпадении/битом JSON кэш игнорируется целиком.
`make baseline` собирает хост с `-msse2` (минимум SSE2, SIMD-путь
выбирается в рантайме).

Осталось: добавить измеренные строки для других arch family по мере
появления карт (сейчас на них работают дефолты и пользовательский кэш);
полноценный CPU runtime dispatch (сейчас без AVX собирается отдельной
сборкой).

### 5. Дальше

- очередь запросов на уровне библиотеки — сделано для `kl_generate()`
  (FIFO на модель с отменой и дедлайном; `serve` дополнительно держит
  ограниченную очередь и отдаёт 503); snapshot/prefix cache на уровне
  модели (один горячий системный префикс);
- метрики: tok/s, prompt eval, cached_tokens, VRAM;
- `tools/serve.c` — тонкий слой над библиотекой;
- биндинги: Python через `ctypes` и header-only C++17 `kepler.hpp` —
  сделано; Rust/Go — по запросу;
- ABI: `KEPLER_API_VERSION` (сейчас 2), opaque-структуры, `struct_size`
  в opts — сделано;
  стабильность — только после этапа 1.

## Чего не делаем

- обучение, файнтюн, тензорный параллелизм (TP; на P102/Pascal без NVLink
  не планируется — для нескольких GPU есть только layer split/pipeline);
- другие архитектуры кроме qwen35/GDN и Gemma 4 (текст и звук на CPU,
  изображения через `gemma4v` с CPU/GPU-башней; Qwen3.8 на arch
  qwen35 с `output_gate_type=swish` и untied head поддержана; Gemma 4 MoE,
  Qwen4/QSA — нет);
- стабильный ABI 1.0 до разреза модели/сессии;
- C++/Rust API как основной: C ABI достаточно для Python и Go;
- не обещаем sm_30 на новых драйверах, где NVIDIA его уже убрала.

## Что решить до кода

1. Какие карты целевые: Kepler + одна современная (sm_75/86) для проверки
   или широкий набор 30/50/61/75/86?
2. Одна сборка на все карты (fat packs) или сборка под локальную (проще,
   но не годится для поставки)?
3. Autotune: только мелкие shape или ничего, пока нет второй карты?
4. Нужны ли N сессий сразу, или на первом этапе хватит одной?

Лицензия позволяет: MIT, код можно линковать в закрытый проект.
