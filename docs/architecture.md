# Архитектура

Один decode-шаг = один проход по 24 trunk-слоям qwen3.5 + LM head. Prefill идёт
чанками до 64 токенов: плотные проекции считаются батчем (B=2/4/6), а
рекуррентные состояния (conv-ring, GDN, KV) обновляются строго по токенам в
порядке позиций. Attention на prefill идёт плиточным ядром.

## Поток одного токена

```
host:  token id -> embedding row (f32)          (4 KB H2D)
       pos -> d_pos                              (4 B H2D)
gate:  весь граф слоёв на устройстве            (CUDA graph replay)
       argmax по логитам на устройстве           (1 блок, 1024 потока)
       индекс следующего токена <- d_arg_idx     (4 B D2H, жадный режим)
       логиты <- d_logits                        (только для parity-тестов)
       stream sync
```

В жадном режиме host↔device трафика на токен: 4 КБ вток + 4 Б позиции +
**4 Б индекса**. Копирование ~1 МБ логитов осталось только в тестах
(`qw_forward_gpu(..., logits)`), для генерации используется
`qw_forward_gpu_greedy`.

### Слой (порядок важен, сверен с CPU-эталоном)

```
xn  = rmsnorm(x, attn_norm)
attn-ветка (full attention каждые 4 слоя) или GDN-ветка:
  GDN:    qkv  = W_qkv @ xn                 (Q6_K)
          z    = W_gate @ xn                (Q4_K)
          qkv  = conv_silu(qkv, conv1d, conv_state)
          decay, beta = gdn_prep(W_alpha, W_beta, xn, dt, ssm_a, ssm_dt)
          q,k  = l2norm(q), l2norm(k)
          gdn(q, k, v, state, decay, beta, out)
          out  = gated_rmsnorm(out, z, ssm_norm)
          attn = W_ssm_out @ out            (Q5_K)
  ATTN:   qg = W_q @ xn; k = W_k @ xn; v = W_v @ xn   (qg = [q | gate], 4096)
          q,k = rmsnorm_heads, rope(q), rope(k), k/v -> KV cache
          out = attn_decode(q, kcache, vcache, pos)   (один warp на голову)
          out *= gate_act(gate)              (внутри attn_decode, ДО o-proj;
                                               sigmoid по умолчанию, swish у 3.8)
          attn = W_o @ out
x += attn
ffn_res = x
xn2 = rmsnorm(x, post_attention_norm)
fg, fu = W_gate @ xn2, W_up @ xn2            (Q4_K)
attn = W_down @ silu_mul(fg, fu)             (Q6_K)
x = ffn_res + attn
```

Финал: `xn = rmsnorm(x, output_norm)`, `logits = head @ xn`, где `head` —
`output.weight`, если он есть в GGUF (untied, как у Qwen3.8-27B), иначе
`token_embd` (tied Q6_K). Затем `argmax_f32` по `n_vocab` на устройстве;
tie-break — меньший индекс, как у `if (v[i] > best)` на хосте.

RoPE cos/sin считается на CPU один раз в таблицу `[max_t][n_rot]` — точно, без
approx-тригонометрии. `pos` в attention-ядрах читается из device-скаляра
`G->d_pos`, поэтому граф капчурится один раз и переиспользуется на всех позициях.

## Память

| буфер | что |
|---|---|
| веса | по тензору: `sc` (fp16), `mn` (fp16, только Q4_K/Q5_K), `q` |
| KV-кэш | `d_kcache[il]`, `d_vcache[il]`, `max_t × n_kv × head_dim` |
| GDN-состояние | `gdn_state[il]`, персистентное, 18 слоёв |
| скретч | `d_x`, `d_xn`, `d_attn`, `d_qkv*`, `d_z`, `d_fg`, `d_fu`, `d_decay`, `d_bt`, `d_scores`, `d_logits` |
| argmax | `d_arg_val` (f32), `d_arg_idx` (u32) — результат LM head |

`d_scores` (attention-скоры) лежит в глобальной памяти: `.extern .shared` этот
ptxas (драйвер 470) не парсит.

`max_t` задаётся при `qw_gpu_new(m, max_t)` и определяет размер KV-кэша.

## CUDA graph

Первый токен исполняется и одновременно капчурится (`gpu_capture_begin` /
`emit_token` / `gpu_capture_end`), дальше каждый токен — `gpu_graph_launch`.
Capture работает на CC 3.0 с драйвером 11040 (CUDA 11.4), проверено отдельным
тестом. Выигрыш маленький (~1.1 мс), но бесплатный. `KLLM_NOGRAPH=1` — A/B.

## Профиль (KLLM_PROF=2, 14 токенов, после unroll/интерливания)

Профиль снимается в no-graph режиме с sync после стадий, поэтому включает
накладные расходы на ~380 запусков; продакшн-режим с графом немного быстрее.

| стадия | мс | доля | что входит |
|---|---|---|---|
| `proj_gemv` | 27.2 | 58% | qkv/gate/ssm_out, q/k/v/o, ffn_gate/up + rmsnorm |
| `head` | 13.1 | 28% | LM head Q6_K (22.1 ГБ/с) + argmax |
| `ffn_down` | 5.0 | 11% | `W_down @ silu_mul(...)` + residual |
| `gdn_ops` | 1.5 | 3% | conv_silu, gdn_prep, l2norm, gdn, gated_rmsnorm, attn prep/decode |
| `attn_add` | 0.3 | 1% | 24 residual add (в основном launch overhead) |
| **итого** | **47.2** | | 46.8 мс/токен с графом = 21.4 tok/s (forward-only) |

Вывод не изменился: двигать надо байты на токен и распаковку, а не накладные
расходы. Подробности — [formats.md](formats.md); бюджет считается
`./tools/budget`.

## Исполнитель ONNX

ASR и TTS не тянут onnxruntime: граф исполняет `src/onnx_exec.c` на своих
CPU-ядрах и на CUDA-ядрах `src/onnx_gpu.c`. Операторы выбраны по таблицам
(`cpu_*_ops`/`gpu_*_ops`). Акселератор описан одной записью `OxAccel`
(`name`, `init`, `has_op`, `run`): добавить backend — значит заполнить эту
таблицу, а не править диспетчер; `ox_set_accel` выбирает его по имени, а
неизвестное имя — ошибка. Поэтому покрытие можно напечатать, а не угадать:
`tools/onnx_probe --ops` показывает, сколько узлов конкретного графа
останется на карте (VITS ~48%, GigaAM CTC ~98%) и какие операторы есть
только на CPU. Оператор, которого нет ни в одной таблице, — явная ошибка
загрузки, а не тихий пропуск; узел с GPU-ядром, не принявший форму, падает
на CPU с однократным предупреждением и счётчиком (`OX_FB=1` — список).

То, что раньше было именами в коде, теперь описывает `kepler.json` рядом с
моделью: имени рёбер графа, профиля текста, выходного тензора, частоты.
Структурная часть у ONNX-пайплайнов общая (`src/pipeline.c`): разобрать
каталог/файл модели, загрузить и проверить `kind` манифеста, выбрать граф
(`model.onnx`/`model_zero.onnx` у TTS, `v4_ctc.int8.onnx` у ASR или
`graph` из манифеста), открыть исполнитель и применить `KEPLER_*_GPU`;
адаптер (TTS/ASR) называет только рёбра, токенизатор и декодер.
Умолчания видов пайплайнов — переменные окружения, имена файлов и
исторические установленные каталоги — живут в одном реестре
`src/pipelines.c`; адаптеры и автопоиск берут их оттуда, а неизвестный
`kind` отвергается. Формат общий для TTS, ASR, vision и audio
(`src/manifest.c`),
исторические имена остаются умолчаниями, поэтому новый чекпоинт того же
семейства добавляется данными. Vision тоже ищется в
`~/.local/share/kepler/vision` по `kepler.json` (`mmproj`), если
`--mmproj` не задан и рядом с моделью нет подходящего `mmproj*.gguf`.
Для vision манифест называет `mmproj` (по умолчанию `mmproj.gguf`),
а каталог чужой модальности отвергается до открытия GGUF. Автопоиск
проектора сверяет и ширину (`projection_dim` с `embedding_length`), и
архитектуру (`qwen3vl_merger` для qwen35, `gemma4v` для gemma4).
Аудио Gemma 4 (`gemma4a`) идёт тем же форматом: `kind: "audio"`,
`family: "gemma4a"`, ключ `mmproj` (по умолчанию `mmproj.gguf`),
`KEPLER_AUDIO_MMPROJ` и автопоиск в `~/.local/share/kepler/audio`.
Скорость — контракт: `make perf-baseline` снимает точку, `make perf-gate`
сравнивает с ней по prompt/prefill/decode и падает при просадке сверх
допуска. У звука свой гейт: `make perf-audio-baseline` синтезирует одну
фразу и распознаёт её, `make perf-audio-gate` сравнивает RTF синтеза и
время распознавания (допуск 15%). По умолчанию меряется карта
(`PERF_TTS_GPU=1`, `PERF_ASR_GPU=1`), поэтому молчаливый уход на CPU
виден как просадка в разы, а не как «всё зелёное». У vision — свой:
`make perf-vision-baseline` кодирует фиксированный узор и пишет время
загрузки mmproj и кодирования; без модели гейт честно пропускается.
`make conform-audio` — сквозная сверка CPU↔GPU на реальных моделях:
одна фраза синтезируется обоими бэкендами и сравнивается по сэмплам
(длина, LSB, SNR), затем распознаётся обоими и сравнивается текст.
Внешний эталон, не только CPU↔GPU: `tools/onnx_dump.py` прогоняет граф
под ONNX Runtime (только для тестов) и пишет все выходы узлов,
`tools/onnx_run` исполняет тот же граф нашим интерпретатором и сверяет
тензор за тензором. `make conform-onnx` делает это для найденных
TTS-графов (`~/.local/share/kepler/*/*/model.onnx`); без onnxruntime —
честный skip. Тензоры, зависящие от `Random*`, помечаются в дампе и
пропускаются: два RNG не дадут одинаковых сэмплов. На ru_vits сверено
4173 тензора (2096 зависящих от шума пропущено), на mms_rus — 6304;
худшее расхождение 1.8e-4 при допуске 1e-3. Любой другой граф сверяется
явным аргументом: `tools/conform_onnx.py MODEL --frames 64` (так проверен
ASR GigaAM `v4_ctc.onnx`: 2270 тензоров, 0 расхождений при 1e-3). Для
квантованного int8-экспорта эталоном служит fp32-граф: в int8 разница
float-ядра 5e-7 сама по себе пересекает границы `DynamicQuantizeLinear`,
и дальше 1 LSB входа растёт по слоям; арифметика `MatMulInteger` при
одинаковых входах совпадает с numpy до бита, а сам int8-граф закрыт
CPU↔GPU-сверкой и проверкой текста. Отдельно `make conform-ops` гоняет
83 маленьких однооператорных графов против ONNX Runtime: краевые оси,
broadcast, отрицательные индексы и шаги, асимметричные `pads` свёрток,
границы квантования. Он же ловит ошибки семантики, которых не видно на
согласованных CPU/GPU ядрах; без onnxruntime — skip. Все
сверки собраны под `make conform` (`conform-vision conform-onnx
conform-ops conform-audio`); часть без своей модели или без onnxruntime
честно пропускается, поэтому цель годится для машины без карты.

## Vision на карте

Башня CLIP выбирает бэкенд сама: до 96 патч-токенов (24 выходных) считает
CPU (`src/vision.c` — эталон), дальше — карта (`src/vision_gpu.c`), потому
что загрузка весов — фиксированная цена, а CPU растёт с сеткой патчей; на
GT 740M 12 выходных токенов — паритет, 24 — уже ~2x, 192 — 6.6x.
`KEPLER_VISION_GPU=1` принудительно включает карту, `=0` — CPU. Патч-эмбеддинг остаётся на CPU: там один
GEMM по пикселям, и пересылать их на карту дороже, чем посчитать.
Веса перекладываются на хосте в 16×16 тайлах (параллельно по пулу CPU) и
загружаются в один общий staging-буфер на устройстве; тот же буфер
перезаписывается следующим весом. Поэтому пик на карте — один вес
(≤16 МБ у 4B) плюс три активационных буфера (`x`, `h`, `qkv/FFN` и блок
счётов внимания) и мелкие векторы: ~26 МБ на дефолтных 352×352 и ~40 МБ на
1 MPix, а не все ~1.1 ГБ весов. После post-LayerNorm на устройстве остаются
только скрытые состояния `[n, C]`: 2×2 merge и проектор считаются на CPU
(~14 GFLOP, а вес `mm.0` — 64 МБ, которым не место рядом с частично
выгруженной LLM). После кодирования скретч возвращается драйверу
(`og_pool_trim`), а не остаётся в кэше ONNX-исполнителя: иначе ~40 МБ были
бы заняты всю сессию.
Сбой на любом шаге (аллокация, загрузка, запуск) возвращает 1, и
`vision.c` достраивает ответ на CPU: частично-GPU результата не бывает.

Операторы — те же общие ядра, что у ONNX-исполнителя: `MatMul`
(`mm_f32` nn/nt с явными шагами строк, без перекладок активаций),
`LayerNormalization`, `Softmax` и четыре маленьких ядра (`vision_gelu`,
`vision_bias`, `vision_add`, `vision_qkv_rope` — qkv-биас и 2D RoPE одним
проходом, масштаб `1/sqrt(D)` сворачивается в q). Единственная перекладка
за кадром — вес GGUF `[out, in]` -> `[in, out]` на хосте при загрузке:
MatMul тогда читает B построчно и выдаёт ~100 вместо ~8 GFLOP/s. На GT 740M
загрузка 1.1 ГБ весов 4B занимает ~10 с (фиксированная цена на изображение),
сам проход — единицы секунд. Сверка CPU↔GPU на 768 патч-токенах:
`rel L2 ≈ 2.6e-5` по выходу проектора; на 4B 384×288 (108 токенов) CPU
28.4 с против 4.5 с на карте. `make conform-vision`
прогоняет один узор обоими бэкендами на 12/48/192 токенах и сверяет
эмбеддинги (`rel L2` ≤ 1e-3, факт 3.5e-6…2.6e-5); без mmproj — skip.

Башня Gemma 4 (`src/vision_gemma4_gpu.c`) устроена так же: patch-сборка и
cos/sin-таблицы для реальных `Wp`/`Hp` готовятся на хосте, веса грузятся и
освобождаются по слою, скретч возвращается через `og_pool_trim`. На GT 740M
загрузка слоёв фиксированная, поэтому авто-порог выше — 256 патч-токенов
(примерно 16×16); `KEPLER_VISION_GPU=1/0` форсирует карту/CPU. Каждый
ViT-слой — это RMSNorm, клип `in/out` вокруг q/k/v/out/gate/up/down,
per-head RMSNorm Q/K/V, 2D NEOX RoPE (x для первой половины головы, y для
второй), полное двунаправленное внимание блоками по 64 запроса
(строка score дополняется до кратности 4, `g4_softmax` читает шаг строки),
tanh-GEGLU и post-RMSNorm с residual. Внимание отдаёт `mm_f32_nt`/`mm_f32_nn`,
остальное — отдельные ядра `g4_rmsnorm` (weighted/weightless), `g4_clamp`,
`g4_pos_add`, `g4_geglu`, `g4_rope2d`, `g4_pool` (3×3 average pool,
свёрнутый с `sqrt(C)`), `g4_softmax`. Сверка CPU↔GPU на Gemma 4 mmproj:
`rel L2 ≈ 2.7e-6` (192×192 -> 288×432, 81 токен), укладывается в допуск
1e-3; `tests/test_vision` проверяет 48×48 и 96×96 при наличии карты.
Текстовая модель Gemma 4 при этом остаётся CPU-only для картинок
(`rt_feed_embd_impl` требует CPU-бэкенд), так что GPU-башня работает под
`vision_encode`/`vision_probe`/`chat --image` с `KLLM_CPU=1`; `chat`/`serve`
выставляют этот пин только для Gemma 4 mmproj.

## MRoPE на текстовом пути

Модели с `rope_sections` (Qwen3.5/3.8) считают interleaved mrope по тройке
позиций `(t,h,w)` на токен: обычный текст получает `(pos,pos,pos)`, а
эмбеддинги патчей изображения — `(p0, p0 + j/gw, p0 + j%gw)`. CPU-эталон —
`rope_imrope()` в `src/forward_cpu.c` (выбор оси по `s = i % sect` и
`s % 3` с бюджетом `3*sec[axis]`, вне бюджета позиция 0). GPU повторяет ту
же семантику в `attn_prep` (f16) и `attn_prep_q8` (raw q8 rope): параметры
`mpos_ptr,s0,s1,s2` передаются в PTX, тройка позиций лежит в `d_mpos`
(12 байт в состоянии сессии), для не-mrope моделей `mpos_ptr=0` и остаётся
скалярный RoPE. Тройка доходит и через все стадии layer-split:
`qw_forward_gpu_embd`/`qw_forward_gpu_embd_prefill`, суффиксные варианты
`*_suffix_mrope`, `gpu_split_step_embd`. Проверки: `tests/test_attn` и
`tests/test_attn_q8` сверяют rope с CPU-эталоном на `(5,7,13)`, а
`tests/test_split` — бит-в-бит совпадение logits embedding+mrope на 3
стадиях; живой one-shot Qwen3.5-0.8B + mmproj на GPU даёт верный ответ
(круг/квадрат, «KEPLER 42») и освобождает VRAM энкодера.

## Общие операции

`src/backend_ops.c` — реестр именованных f32-операций (`layer_norm`, `gelu`,
`softmax`, `add`, `matmul`). У каждой записи два набора реализаций:
host-функции (общий CPU-эталон) и CUDA-запускалки общих ядер `onnx.ptx`.
Запись выбирается по имени (`backend_ops_find("cpu"|"cuda")`); неизвестное
имя — NULL, а не тихий fallback. Пока сохранены два host-режима точности,
чтобы переезд адаптеров не менял биты: `layer_norm_f64`/`softmax_f64`
(двойное накопление моментов, путь ONNX CPU) и
`layer_norm_f32`/`softmax_f32` (одиночное, эталон vision).
`matmul_nn`/`matmul_nt` делегируют общему `gemm_f32` и сохраняют его
порядок суммирования; device-запускалки (`matmul_batched_dev`,
`matmul_nt_dev`, `matmul_nn_dev`) — те же `mm_f32` из `onnx.ptx`, что у
ONNX-исполнителя и vision. Vision CPU/GPU и ONNX-исполнитель (CPU и GPU)
берут эти операции из таблицы; `gelu`, `add` и matmul общие для vision
(включая быстрый Conv1d через GEMM). Следующие шаги — rope/conv и
GEMV LLM, без изменения fast path и только для реально общих примитивов.
`tests/test_backend_ops` проверяет полноту таблицы, совпадение бит
in-place и out-of-place, layouts matmul и семантику осей softmax.

## Файлы

| файл | роль |
|---|---|
| `src/gguf.c` | парсер GGUF (метаданные + тензоры) |
| `src/qfmt.c` | ggml -> внутренний репак, CPU-декодеры |
| `src/qfmt_gemv.c` | CPU GEMV: fused dots, int8/q8_K, batched prefill, worker pool |
| `src/gpu.c` | libcuda-обёртка, JIT PTX, GEMV, граф, bench, lint |
| `src/gpu_tune.c` | кэш автоподбора и план запуска (launch plan) |
| `src/model.c` | hparams и веса из GGUF, arch из `general.architecture`, tied/untied head |
| `src/forward_cpu.c` | CPU-эталон (якорь корректности) |
| `src/gpu_model.c` | загрузка всех тензоров на GPU, KV-кэш, rope-таблица |
| `src/gpu_ops.c` | обёртки elementwise/GDN/attention-ядер |
| `src/forward_gpu.c` | публичные GPU-входы и профиль |
| `src/gpu_decode.c` | однотокенный decode-граф и CUDA-graph |
| `src/gpu_prefill.c` | чанки prefill, scratch-буферы, GEMV-dispatch |
| `src/gpu_gdn.c` | рекуррентная (GDN) ветка слоя, decode и батч |
| `src/gpu_attn.c` | полновниманиевая ветка слоя, decode и батч |
| `src/forward_gpu_internal.h` | общий профиль и интерфейс стадий |
| `src/onnx.c` | парсер ONNX |
| `src/onnx_exec.c` | backend-neutral исполнитель графа и диспетчер операторов |
| `src/onnx_exec_cpu.c` | CPU-математические/параллельные операторы ONNX и воркеры |
| `src/onnx_exec_cpu_shape.c` | CPU-операторы формы и перемещения данных (shape, gather/slice/concat, pad, scatter и т. п.) |
| `src/onnx_exec_gpu.c` | диспетчеризация операторов ONNX на устройство |
| `src/onnx_exec_internal.h` | приватные структуры/хелперы ONNX-исполнителя |
| `src/onnx_gpu.c` | CUDA-ядра операторов ONNX |
| `src/gemm_f32.c` | общий fp32 GEMM: `nn` для ONNX MatMul, `nt` для проектора vision |
| `src/backend_ops.c` | реестр именованных f32-операций: CPU-эталоны и CUDA-запускалки общих ядер (`layer_norm`, `gelu`, `softmax`, `add`, `matmul`) |
| `src/vision.c`, `src/vision_image.c` | башня CLIP: препроцессинг изображения и сам проход |
| `src/vision_gpu.c` | башня CLIP на карте (merge и проектор — CPU; авто с 96 патч-токенов, `KEPLER_VISION_GPU=1/0` форсирует) |
| `src/vision_gemma4.c` | Gemma 4 vision (CPU-эталон): patch-embedding 48×48, 2D RoPE, 3×3 average pool, проектор с GELU |
| `src/vision_gemma4_gpu.c` | башня и проектор Gemma 4 на карте (авто с 256 патч-токенов; `KEPLER_VISION_GPU=1/0` форсирует) |
| `src/audio.c`, `src/audio_gemma4.c`, `src/audio_gemma4_mel.c` | Gemma 4 audio (`gemma4a`, CPU): манифест/загрузка, log-mel frontend, Conformer и проектор; `rt_feed_audio` в `src/runtime_media.c` |
| `src/asr.c`, `src/tts.c`, `src/tts_text.c` | пайплайны GigaAM CTC и VITS на этом исполнителе; словарь и токенизатор TTS |
| `src/pipeline.c` | общая обёртка ONNX-пайплайна: `kepler.json`, граф, исполнитель, выбор бэкенда |
| `src/pipelines.c` | реестр видов пайплайнов: env-переменные, имена файлов, исторические каталоги, автопоиск |
| `src/manifest.c` | чтение `kepler.json`: рёбра графа и параметры пайплайна |
| `src/model_dir.c` | общие правила: каталог/файл, путь манифеста, side-файлы, `kind` |
| `src/families.c` | явный список семейств и их статусов (`supported`/`experimental`) |
| `src/runtime.c`, `src/runtime_gpu.c` | загрузка модели/сессий, forward-диспетчер; планирование VRAM и загрузка весов на GPU |
| `src/runtime_snap.c`, `src/runtime_spec.c`, `src/runtime_media.c` | снапшоты префикса и restore; спекулятивный decode; медиа-входы |
| `src/runtime_internal.h` | приватное состояние `Runtime`/`RtModel`/`RtSnap` |
| `src/chat.c`, `src/chat_render.c` | разбор tool-call и диалекты; рендер промптов (ChatML, generic, JSON, Gemma 4 DSL) |
| `src/chat_ui.c`, `src/chat_ui_render.c` | состояние чата; раскладка и отрисовка кадра |
| `tools/serve.c`, `tools/serve_chat.c`, `tools/serve_http.c` | HTTP-сервер, генерация/чат и общий HTTP-слой |
| `tools/serve_audio.c`, `tools/serve_image.c`, `tools/serve_queue.c` | аудио-входы/выход, изображения и vision, очередь и idle-prewarm |
| `tools/kepler.c`, `tools/kepler_runs.c`, `tools/kepler_pull.c` | CLI, запуск/демон моделей и `kepler pull` |
