# libkepler — библиотечный API

`libkepler.so`/`.a` собирает движок в переиспользуемую библиотеку без
зависимости от CLI и сервера. Публичная граница — `include/kepler.h`
(типизированный C API) и header-only `include/kepler.hpp` (C++17 RAII);
`include/runtime.h` и `include/sampler.h` остаются для низкоуровневого
доступа. Команды, конфиг и замеры движка — в `README.md` и
`docs/kepler-cli.md`.

## Сборка и проверка

```sh
make lib       # lib/libkepler.{so,a}, lib/pkgconfig/kepler.pc
make smoke     # ctypes-смоук без модели
KLLM_MODEL=model.gguf make smoke   # загрузка модели + две сессии
make test      # в том числе tests/test_kepler_cpp (CPU-only)
make baseline  # сборка с SSE2 и скалярными fallback-путями
```

Встраивание:

```sh
cc $(pkg-config --cflags kepler) app.c $(pkg-config --libs kepler)
```

Ядра ищутся в `$KLLM_KERNELS`, рядом с исполняемым файлом, рядом с
`libkepler.so` (через `dladdr`), затем в `kernels`. `kepler.pc` переносимый
(`${pcfiledir}`), поэтому `make install PREFIX=...` не ломает пути.

## Объекты и время жизни

| объект | что внутри | время жизни |
|---|---|---|
| `kl_device` / `KlDeviceOps` | CUDA-контекст/поток, модули, память, графы, события | процесс |
| `kl_model` | загруженный GGUF, hparams, токенизатор, веса host/device | общий, refcount |
| `kl_session` | KV/GDN/conv-состояние, история, RNG, logits, scratch | один диалог |
| `Runtime` | низкоуровневая сессия движка (используется `kl_session`) | как `kl_session` |

`kl_model_load()` грузит веса и токенизатор один раз; `kl_session_new()`
открывает сессию на этой модели, `kl_session_free()` закрывает её. Модель
переживает все свои сессии; веса и токенизатор не копируются. `QwGpu`
хранит только веса и конфигурацию, `QwGpuState` — состояние конкретной
сессии (KV, recurrent state, scratch, CUDA-графы).

Бэкенд выбирается один раз при создании сессии: `cpu`, `cuda` или `hybrid`
(первые `il0` слоёв на CPU, остальные на GPU); для одной модели на
нескольких картах используется layer split (`KLLM_DEVICES`/`KLLM_SPLIT`).
Все вызовы CUDA driver API идут через таблицу `GpuDriver`
(`include/gpu_driver.h`), а операции памяти/модулей/запусков/графов — через
`KlDeviceOps` (`include/kl_device.h`). Это позволяет тестировать драйвер и
устройство на фейковой таблице без GPU/CUDA (`tests/test_gpu_driver`,
`tests/test_kl_device`).

## Основной C API (`kepler.h`)

```c
typedef enum {
    KL_OK = 0, KL_EINVAL, KL_ENOENT, KL_ENOMEM,
    KL_EGPU, KL_EIO, KL_ECTX, KL_EUNSUPPORTED,
    KL_ECANCELED, KL_ETIMEDOUT
} kl_status;

// Устройства и возможности
int       kl_device_count(void);
kl_status kl_device_query(int index, kl_device_info *out, kl_error *err);
kl_status kl_device_caps(int index, kl_caps *out, kl_error *err);

// Модель
void kl_model_opts_default(kl_model_opts *o);    // GPU on, auto split, auto ctx
kl_status kl_model_load(const char *path, const kl_model_opts *opt,
                        kl_model **out, kl_error *err);
void      kl_model_ref(kl_model *m);
void      kl_model_unref(kl_model *m);
int       kl_model_n_layer(const kl_model *m);
int       kl_model_n_ctx(const kl_model *m);
int       kl_model_n_vocab(const kl_model *m);
int       kl_model_on_gpu(const kl_model *m);
size_t    kl_model_state_bytes(const kl_model *m, const kl_session_opts *o);

// Сессия
void kl_session_opts_default(kl_session_opts *o);
kl_status kl_session_new(kl_model *m, const kl_session_opts *o,
                         kl_session **out, kl_error *err);
void      kl_session_free(kl_session *s);
kl_status kl_session_reset(kl_session *s);
int       kl_session_n_ctx(const kl_session *s);
int       kl_session_pos(const kl_session *s);
const char *kl_session_backend(const kl_session *s); // "cpu"/"cuda"/"hybrid"/"none"
int       kl_session_eos(const kl_session *s);
int       kl_session_is_eog(const kl_session *s, int id);

// Токены и генерация
kl_status kl_encode(kl_session *s, const char *text, int *ids, int cap, int *n);
kl_status kl_prefill(kl_session *s, const int *ids, int n);
kl_status kl_feed(kl_session *s, int token);
kl_status kl_sample(kl_session *s, const SampleParams *p, int *token);
const float *kl_logits(kl_session *s);

typedef int (*kl_token_fn)(void *ud, int id, const char *piece, int stop);
kl_status kl_generate(kl_session *s, const int *prompt, int n,
                      const SampleParams *p, kl_token_fn fn, void *ud);
void kl_session_cancel(kl_session *s);
void kl_session_set_timeout(kl_session *s, int timeout_ms);
```

`struct_size = sizeof(...)` в опциях сохраняет совместимость при добавлении
полей: заполняйте структуры через `*_opts_default()`. `cancel()` можно
звать из другого потока или из callback; флаг сбрасывается в начале
следующего `kl_generate()`. Таймаут `<= 0` выключает дедлайн. Подробные
комментарии и структуры опций — в `include/kepler.h`.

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

## Python и C++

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

## Что не входит в `kl_*`

Удалённые бэкенды (`llama://host:port`, `cloud://MODEL`) живут в
`include/remote.h` / `src/remote.c` и используются `tools/chat`: чат
оставляет себе промпт, историю, инструменты и UI, а движок только выдаёт
токены; `remote_set_history()`, `remote_token_count()` и
`remote_generate()` управляют переотправляемым транскриптом. MCP-клиент —
`include/mcp.h` / `src/mcp.c` (stdio и Streamable HTTP), также только для
фронтенда. Транспорт «супервизор ↔ воркер» и пул моделей —
`include/engine_rpc.h`, `engine_client.h`, `engine_worker.h`,
`gpu_pool.h`; они остаются внутренним слоем (публичный `kepler.h` их не
включает). Пул HTTP-реплик движка (`kepler serve start --workers/--devices`)
устроен проще: супервизор сам запускает несколько `serve` и балансирует
запросы по HTTP.

## Ограничения

- Один процесс ведёт одну активную карту по умолчанию; несколько карт
  доступны через layer split, но не через тензорный параллелизм.
- `n_threads`, `kv_k`, `kv_v` в `kl_session_opts` зарезервированы;
  контекст больше контекста модели даёт `KL_ECTX`.
- Плотный `qwen3` и архитектуры без загрузчика не поддерживаются;
  неподдерживаемая модель возвращает ошибку `kl_model_load`.
- Gemma 4 пока использует CPU-путь для текста и аудио; vision-энкодер
  умеет GPU, но это preview-функциональность.
