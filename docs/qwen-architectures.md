# Архитектуры Qwen3.8 / Qwen4 и что из этого следует для движка

Данные взяты из `config.json` на Hugging Face (декабрь 2026), а не из пересказов.

## Qwen3.8-27B — dense, та же архитектура, что 3.5

`architectures: Qwen3_5ForConditionalGeneration`, `model_type: qwen3_5` — то есть
GGUF-конвертер llama.cpp собирает её тем же arch-ключом `qwen35`, что и нашу 0.8B.
Qwen3.8 = «3.5, но больше и лучше обучена», без смены блока.

| параметр | Qwen3.5-0.8B (наша) | Qwen3.8-27B |
|---|---|---|
| hidden | 1024 | 5120 |
| слоёв | 24 (+1 MTP) | 64 (+1 MTP) |
| раскладка | 3 × GDN + 1 × Gated Attention, ×N | то же, ×16 |
| GDN heads | 16 K / 16 V | **16 K / 48 V** |
| GDN head_dim | 128 | 128 |
| attention | 8 Q / 2 KV / hd 256 | **24 Q / 4 KV / hd 256** |
| rope dim | 64 (0.25 от 256) | 64 (0.25 от 256) |
| ffn | 3584 | 17408 |
| vocab | 248320 | 248320 (padded) |
| lm head | tied (`token_embd`) | **untied (`output.weight`)** |
| MTP | 1 слой | 1 слой, multi-step training |
| прочее | — | vision tower, mrope (interleaved), `output_gate_type: swish` |

Важное: у 27B **value-голов GDN в 3 раза больше, чем key** (48 против 16), а LM
head не связан с эмбеддингами.

## Qwen3.8-Flash-Next — открытый предпросмотр архитектуры Qwen4

`architectures: Qwen4ExpForConditionalGeneration`, `model_type: qwen4_exp`.
Модель card прямо называет её «experimental preview of the architecture that will
underpin Qwen4». 125B всего / 6B активных + 51B n-gram + 4B MTP.

| блок | значение |
|---|---|
| hidden | 2560 |
| слоёв | 48 = 12 × (3 × GDN + 1 × QSA) |
| attention | **QSA** (Qwen Sparse Attention): 24 Q / 2 KV, hd 256, rope 64; indexer MQA 4 Q / 1 shared K, hd 128, budget 512 блоков = 2048 токенов |
| GDN | 16 K / 48 V, hd 128 |
| MoE | 512 экспертов, 10 routed + 1 shared, expert ffn 640, hidden 2560 |
| n-gram embedding | 20M биграмм/триграмм на слое 2 (`ngram_size 3`, 128 shard'ов, 8 голов) — 51B параметров |
| gated residual | 4 ветки, bottleneck rank 320 (`hc_count`, `hc_lowrank`) |
| PLE | per-layer embedding, dim 2560, слой 2, conv 4 |
| MTP | 1 слой, hybrid (`full_attention`), rope 1e7 |
| vocab / head | 248320, untied |
| `output_gate_type` | sigmoid |

Четыре новых идеи Qwen4 по сравнению с 3.5/3.8:

1. **QSA вместо плотного full-attention** — выбор не отдельных токенов, а
   микроблоков, с отдельной маленькой «indexer»-головой, которая считает бюджет.
2. **Gated Residual** — data-dependent read gate по расширенному residual-потоку и
   скалярный write gate на ветку.
3. **N-gram Embedding** — параметры масштабируются таблицей, а не вычислением;
   её можно оффлоадить (и она огромная: 51B).
4. **MoE после каждого attention-блока** — 512 экспертов, 10 активных.

## Что это значит для нашего движка

Наш `forward_gpu.c` реализует именно стек 3.5: 3 × GDN + 1 × full attention,
плотный FFN, tied head. Из перечисленного выше уже параметризовано:

- слои, hidden, ffn, n_head/n_head_kv/head_dim/n_rot — из GGUF-метаданных;
- `full_attention_interval` — из метаданных, ветка слоя выбирается по номеру;
- `attn_decode` принимает `rep = n_head / n_kv` (8/2 и 24/4 пойдут);
- `attn_prep` принимает `nhead`, `nkv`, `hd` — generic;
- `n_vocab` берётся из `token_embd`, launch config считается от формы;
- arch-префикс метаданных читается из `general.architecture` (не хардкод);
- `output.weight` (untied head) загружается и используется, если есть;
- `output_gate_type` читается из метаданных: по умолчанию `sigmoid`,
  `swish`/`silu` дают `g*sigmoid(g)` во всех CPU/GPU attention-ядрах;
- запас `QW_MAX_LAYER` поднят до 80 (27B — 64 слоя);
- GDN-размерности (`conv_dim = 2*key + value`) выводятся из `ssm.*` — для 27B
  получится 10240 строк `attn_qkv`, как и должно быть.

Чего нет и что понадобится:

| фича | статус | работа |
|---|---|---|
| `output.weight` (untied head) | **сделано** | грузится отдельным тензором, head-GEMV идёт из него |
| GDN V-heads ≠ K-heads (48/16) | **сделано** | `k_head = v_head % n_k_heads`, state/decay/beta по v-head; `tests/test_gdn` (relerr < 5e-8) |
| `output_gate_type: swish` vs `sigmoid` | **сделано** | параметр гейта из метаданных, CPU/GPU decode/split/tile; `test_untied`, `test_attn`, `test_attn_q8`; на 27B ещё не гоняли |
| MoE (512 экспертов) | нет | отдельные ядра, роутер, expert-ffn; для 1B-плотной не нужно |
| QSA + indexer | нет | новая attention-ветка; для плотной 1B может остаться обычный full attention |
| Gated Residual | нет | изменить `x += out` на гейтованный residual |
| n-gram embedding | нет | отдельная таблица + слой 2; на 2 ГБ VRAM нереально |
| PLE | нет | отдельный эмбеддинг на слое 2 |
| mrope (interleaved) | 1D rope | для текста не нужно, для vision — да |

### Про «Qwen4-1B»

Qwen официально говорит, что «open-weight, smaller-scale models from the Qwen4
series will soon be released». Если появится Qwen4-1B, вероятны два варианта:

1. **Плотная** модель того же класса, что 3.8-27B (наследует `qwen3_5`-блок,
   просто меньше слоёв/ширины). Три первых пункта таблицы (untied head,
   GDN 48/16, активация гейта) уже поддержаны, так что это скорее проверка
   загрузки/памяти, а не переписывание.
2. **MoE-лайт** по образцу Flash-Next (мало экспертов, n-gram, QSA). Тогда это
   уже другой движок по объёму работы; на GT 740M с 2 ГБ VRAM такая модель всё
   равно не поедет без оффлоада.

Практический вывод: наш текущий путь (3.5-совместимый стек + универсальность по
форматам/размерностям) — правильная ставка. Три «дешёвые» вещи для 27B уже
сделаны: arch-префикс из `general.architecture`, untied `output.weight` и
активация выходного гейта (`output_gate_type`). Проверка на настоящей 27B
остаётся за машиной с достаточной памятью.

## Источники

- `Qwen/Qwen3.8-27B/config.json` (HF, Aug 2026)
- `Qwen/Qwen3.8-Flash-Next/config.json` и model card (HF, Aug 2026)
- Qwen blog «Qwen3.8-Flash-Next: A New Architecture, Towards Ultimate Cost-Efficiency»
- vLLM recipe `Qwen/Qwen3.8-27B.yaml`
