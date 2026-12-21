# `kepler.json`: модель как данные

Каталог модели может содержать плоский `kepler.json`, который описывает
пайплайн и имена в графе. Он читается до загрузки весов, поэтому новое
семейство или новый чекпоинт известного семейства добавляется данными, а не
правкой кода. Исторические имена остаются умолчаниями: без файла всё
работает как раньше.

## Где ищется

| аргумент | манифест |
|---|---|
| каталог `DIR` | `DIR/kepler.json` |
| файл `model.onnx` | `kepler.json` рядом с файлом |
| `KEPLER_TTS_MANIFEST`, `KEPLER_ASR_MANIFEST`, `KEPLER_VAD_MANIFEST`, `KEPLER_VISION_MANIFEST`, `KEPLER_AUDIO_MANIFEST` | явный путь (приоритет) |

Правила общие для TTS, ASR, VAD, vision и audio (`src/model_dir.c`). Пути,
названные в манифесте (`graph`, `vocab`, `mel`, `mmproj`), разрешаются относительно
каталога модели — даже если сам `graph` лежит в подкаталоге; абсолютные пути
берутся как есть.

## Автопоиск установленной модели

Если путь не задан аргументом и не переопределён переменной окружения,
`model_find_installed()` (`src/model_dir.c`) ищет модель под
`~/.local/share/kepler/<kind>/`:

- сначала исторические имена в фиксированном порядке: для TTS это
  `silero_v5_6_ru`, затем `ru_vits`, затем `mms_rus`; старые каталоги без
  `kepler.json` принимаются, если в них есть `model.onnx`;
- затем сам каталог `<kind>`, если в нём лежит подходящий `kepler.json`;
- затем остальные подкаталоги в лексикографическом порядке, но только с
  `kepler.json`, где `kind` совпадает, `family` известна сборке (если
  указана), а файл `graph` (или `mmproj` для vision/audio) существует. Битый
  манифест, чужой `kind`, неизвестное семейство и каталог без графа
  пропускаются — автопоиск не прячет ошибку в случайный соседний каталог.

TTS возвращает найденный каталог, поэтому граф и вспомогательные файлы
выбирает его манифест (`graph` или `model.onnx` → `model_zero.onnx`; для
`family: silero` ещё `dur_graph`, `pitch_graph`, `vocoder_graph`,
`text_config`, `ngram_graph`, `ngrams`). ASR сначала смотрит
`~/.local/share/kepler/asr`, затем исторический кэш Hugging Face. VAD ищет
`~/.local/share/kepler/vad` по `graph` из манифеста (по умолчанию `vad.onnx`,
`kind: vad`), затем кэш Hugging Face `istupakov/gigaam-vad-onnx`; явный путь —
`KEPLER_VAD_ONNX`. Vision
ищет `~/.local/share/kepler/vision` по `mmproj` из манифеста (по умолчанию
`mmproj.gguf`) и подставляется в `chat`, если рядом с текстовой моделью (или
в её непосредственных подкаталогах) нет совместимого `mmproj*.gguf`:
ширина проектора должна совпадать с `embedding_length` модели.
`KEPLER_VISION_MMPROJ` задаёт путь или каталог явно. Audio использует
`~/.local/share/kepler/audio` (по `mmproj`, по умолчанию `mmproj.gguf`) и
`KEPLER_AUDIO_MMPROJ`; `rt_feed_audio` подключает его к Gemma 4.
Явный аргумент, `KEPLER_TTS_ONNX`/`KEPLER_ASR_ONNX`/`KEPLER_VAD_ONNX`/
`KEPLER_VISION_MMPROJ`/`KEPLER_AUDIO_MMPROJ` и `KEPLER_*_MANIFEST` всегда
имеют приоритет.
Умолчания всех пайплайнов
(переменные, имена файлов, исторические каталоги) собраны в одной таблице
`src/pipelines.c`; неизвестный `kind` — ошибка, а не догадка. Тот же выбор
каталогов можно проверить заранее: `tools/model_info --scan
~/.local/share/kepler`.

## Правила

- Плоский JSON-объект; скалярные значения. Вложенные секции пропускаются,
  поэтому манифест может расти, не ломая старые сборки.
- Нет файла — действуют умолчания. Битый JSON — **ошибка загрузки**.
- `kind` не совпал с пайплайном — **ошибка** до открытия графа/GGUF:
  `manifest kind 'asr', expected 'tts'`.
- Назван ребёнок графа, которого в графе нет, — **ошибка** при открытии, а не
  «узел без входа» позже.
- `family` не из списка — предупреждение; список смотрите через
  `tools/model_info --list`.

## Ключи

| ключ | пайплайн | смысл | умолчание |
|---|---|---|---|
| `kind` | все | `tts`, `asr`, `vad`, `vision`, `audio` | не проверяется |
| `family` | все | `vits`, `silero`, `gigaam`, `gigaam-vad`, `qwen3vl`, `gemma4v`, `gemma4a` | не проверяется |
| `graph` | tts, asr, vad | файл графа в каталоге | tts: `model.onnx` → `model_zero.onnx` (Silero: `acoustic_v5_6_ru.onnx`); asr: `v4_ctc.int8.onnx`; vad: `vad.onnx` |
| `mmproj` | vision, audio | файл проектора в каталоге | `mmproj.gguf` |
| `vocab` | asr | словарь (CTC или RNN-T, индекс → строка) | CTC: кэш HF; RNN-T: `v4_rnnt_e2e_vocab.txt` рядом или в кэше |
| `mel` | asr | матрица мел-фильтров | встроенная 161×64; иначе файл `~/.local/share/kepler/asr/gigaam_v4_mel.f32` или `KEPLER_ASR_MEL` |
| `audio_input` | asr, vad | вход мел-признаков | asr CTC: `features`; asr RNN-T: `audio_signal` (`[1,64,T]` f32); vad: `features` |
| `length_input` | asr, vad | вход длин | asr CTC: `feature_lengths`; asr RNN-T: `length` (i64); vad: `lengths` (i64) |
| `logits_output` | asr, vad | выход логитов | asr CTC: `e2e_log_probs`; vad: `logits` |
| `decoder` | asr | RNN-T prediction network (`x`/`h.1`/`c.1` → `dec`/`h`/`c`) | RNN-T: `v4_rnnt_e2e_decoder.int8.onnx` |
| `joint` | asr | RNN-T joint (`enc`/`dec` → `joint`) | RNN-T: `v4_rnnt_e2e_joint.int8.onnx` |
| `encoded_output` | asr | выход энкодера RNN-T (`[1,H,T]` f32; запасной ключ — `logits_output`) | `encoded` |
| `lengths_output` | asr | выход длин энкодера RNN-T (int32/int64) | `encoded_len` |
| `max_tokens_per_step` | asr | предел непустых токенов на один кадр RNN-T (1…1024) | `10` |
| `frontend` | asr | граф потокового фронтенда (включает stateful streaming) | нет |
| `vocab_format` | asr | `indexed` (`токен N`) или `lines` (один токен на строку) | авто по первой строке |
| `future_context_ms` | asr | контекст потокового шага, кратно 40 (40…8000) | `640` |
| `text_input` | tts | вход токенов | `input_ids` |
| `mask_input` | tts | вход маски | `attention_mask` |
| `sid_input` | tts | вход идентификатора голоса | `sid` |
| `audio_output` | tts | выход волны | `waveform` или `output` (авто) |
| `dur_graph` | tts (silero) | предиктор длительностей | `dur_predictor_v5_6_ru.onnx` |
| `pitch_graph` | tts (silero) | предиктор высоты тона | `pitch_predictor_v5_6_ru.onnx` |
| `vocoder_graph` | tts (silero) | вокодер mel → 48 кГц волна | `vocoder_v5_6_ru.onnx` |
| `text_config` | tts (silero) | JSON фронтенда: символы, ударения, исключения | `silero_ru.json` |
| `ngram_graph` | tts (silero) | ONNX-граф ngram-классификаторов | `ngram_core.onnx` |
| `ngrams` | tts (silero) | словарь ngram/ударений (TSV) | `silero_ngrams.tsv` |
| `rate` | tts | частота дискретизации | Silero: 48000; VITS: из `config.json`, иначе 16000 |
| `text_profile` | tts | `mms` или `grapheme` | авто по модели |
| `speaker` | tts | номер или имя голоса | Silero: `xenia` (4); VITS: 0 |

`vocab.json` и `config.json` для VITS задаются переменными
`KEPLER_TTS_VOCAB`/`KEPLER_TTS_CONFIG` или лежат рядом с графом; это не ключи
манифеста. Вспомогательные файлы Silero (`dur_graph` и остальные) — обычные
ключи манифеста и разрешаются от каталога модели; `silero_ngrams.tsv`
поставляется в `data/` и копируется при `kepler voice pull`.

## Примеры

Голос ru_vits (графемный профиль, 16 кГц):

```json
{
  "kind": "tts",
  "family": "vits",
  "text_profile": "grapheme",
  "rate": 16000
}
```

Голос Silero v5.6 (четыре графа, нативный фронтенд, 48 кГц; ставится
`kepler voice pull silero-v5-6-ru`):

```json
{
  "kind": "tts",
  "family": "silero",
  "graph": "acoustic_v5_6_ru.onnx",
  "dur_graph": "dur_predictor_v5_6_ru.onnx",
  "pitch_graph": "pitch_predictor_v5_6_ru.onnx",
  "vocoder_graph": "vocoder_v5_6_ru.onnx",
  "text_config": "silero_ru.json",
  "ngram_graph": "ngram_core.onnx",
  "ngrams": "silero_ngrams.tsv",
  "rate": 48000,
  "speaker": "xenia"
}
```

GigaAM с графом и side-файлами в том же каталоге:

```json
{
  "kind": "asr",
  "family": "gigaam",
  "graph": "giga.onnx",
  "vocab": "words.txt",
  "mel": "filters.f32"
}
```

GigaAM-v4 RNN-T (трансдьюсер: энкодер + decoder + joint; режим включается
непустыми `decoder`/`joint` или `rnnt` в имени графа, decoder и joint
всегда идут на CPU, энкодер — по `KEPLER_ASR_GPU`):

```json
{
  "kind": "asr",
  "family": "gigaam",
  "graph": "model.onnx",
  "decoder": "v4_rnnt_e2e_decoder.int8.onnx",
  "joint": "v4_rnnt_e2e_joint.int8.onnx",
  "vocab": "v4_rnnt_e2e_vocab.txt",
  "audio_input": "audio_signal",
  "length_input": "length",
  "encoded_output": "encoded",
  "lengths_output": "encoded_len",
  "max_tokens_per_step": 10
}
```

GigaAM-v4 VAD (окно 10 с, общий 64-mel фронтенд с ASR; `audio_input`/
`length_input`/`logits_output` можно переопределить):

```json
{
  "kind": "vad",
  "family": "gigaam-vad",
  "graph": "vad.onnx"
}
```

Перед запуском движок проверяет, что у энкодера есть `audio_input`,
`length_input`, `encoded_output`/`lengths_output` (для RNN-T — трёхмерный
f32 `[batch, hidden, time]`), а у decoder/joint — ожидаемые рёбра и
согласованные размерности; `▁` в RNN-T словаре превращается в пробел, как
в эталоне onnx-asr.

Потоковый RNN-T (`frontend` в манифесте; `step` задаётся `graph`):

```json
{
  "kind": "asr",
  "family": "gigaam",
  "graph": "step.onnx",
  "frontend": "frontend.onnx",
  "decoder": "decoder.onnx",
  "joint": "joint.onnx",
  "vocab": "pieces.txt",
  "vocab_format": "lines",
  "audio_input": "features",
  "length_input": "feature_lengths",
  "encoded_output": "encoded",
  "lengths_output": "encoded_lengths",
  "future_context_ms": 640,
  "max_tokens_per_step": 3
}
```

Контракт потокового пакета: `frontend` принимает `[1,64,T]` f32
(`features`), длины (`feature_lengths` i64) и состояния `front_*`, отдаёт
`pre_encoded` `[1,T/4,H]`, `encoded_lengths` и `next_front_*`; `step`
принимает `pre_encoded`, длины, `context_frames` (=`future_context_ms/40`),
`position`, `cache_valid`, `cache_0..53` и отдаёт `encoded` `[1,H,T/4]`,
`encoded_lengths`, `next_position`, `next_cache_valid`, `next_cache_*`;
`decoder` принимает `x` i64 `[?,1]`, `hi`/`ci` f32 `[1,1,320]` и отдаёт
`dec`/`ho`/`co`; `joint` принимает `enc` `[?,768,1]`, `dec` `[?,320,1]` и
отдаёт `joint` `[?,?,1,V]` (blank — последний класс, 1024). `pieces.txt`
содержит по одному токену на строку без индексов (0..1023, blank=1024);
пустая строка после завершающего перевода строки не создаёт лишний класс.
Каждый `next_*` после шага перезаписывает соответствующий вход состояния;
финальный неполный чанк дополняется нулями до кратного размера, а в
`feature_lengths` передаётся фактическое число кадров.

Vision-модель:

```json
{
  "kind": "vision",
  "family": "qwen3vl",
  "mmproj": "mmproj-0.8B-F16.gguf"
}
```

Проектор Gemma 4 отличается семейством (`gemma4v`), всё остальное так же:

```json
{
  "kind": "vision",
  "family": "gemma4v",
  "mmproj": "gemma-4-E2B-it-mmproj-F16.gguf"
}
```

Audio-проектор Gemma 4 (`gemma4a`); звук подаётся через `audio_load` /
`audio_encode` и `rt_feed_audio` (отдельного CLI-флага пока нет):

```json
{
  "kind": "audio",
  "family": "gemma4a",
  "mmproj": "gemma-4-E2B-it-mmproj-F16.gguf"
}
```

## Проверка

```sh
tools/model_info DIR            # манифест, статус семейства, наличие файлов
tools/model_info --scan DIR     # все kepler.json под каталогом
tools/model_info --list         # какие семейства и статусы знает сборка
tools/onnx_probe --ops GRAPH    # покрытие операторов CPU/GPU для графа
```

Статус `supported` в таблице семейств означает, что для семейства есть
поведенческий тест и замер скорости на реальной модели; `experimental` —
работает, но без этой гарантии. В той же таблице лежит подсказка `run`:
`model_info --list` печатает команду, которой запускается модель семейства,
а `model_info DIR` — для конкретного каталога. См. `src/families.c`.
