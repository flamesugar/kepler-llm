# KeplerAI (kepler-llm)

**Русский** · [English](README.en.md)

**KeplerAI** — человекочитаемое имя проекта; репозиторий, бинарь `kepler`,
пакеты и пути установки остаются `kepler-llm` / `kepler`, чтобы не ломать
существующие установки и ссылки.

**Локальные LLM, распознавание и синтез речи, понимание изображений (preview) на NVIDIA Kepler (sm_30) — без CUDA toolkit, без nvcc, без Vulkan.**

Движок работает с `libcuda` напрямую и несёт собственные PTX-ядра, которые
драйвер JIT-компилирует при старте; на CPU он тоже работает, просто медленнее.
Это небольшой читаемый C-движок для старых GPU, которые современные стеки
уже плохо поддерживают.

> Этот README есть на русском (этот файл) и английском ([README.en.md](README.en.md)).
>
> **English version:** [README.en.md](README.en.md).
>
> **Впервые запускаете LLM?** Пошаговая инструкция для новичков, без опыта
> Linux и программирования: [docs/beginner.ru.md](docs/beginner.ru.md).

> **Статус: рабочий движок в активной разработке.** На нём уже можно запускать
> Qwen3.5-0.8B/2B/4B, поднимать OpenAI-совместимый сервер и работать в
> полноэкранном чате, в том числе на CPU без GPU; есть нативные TTS/ASR и
> preview-зрение Qwen3.5-VL. Проект молодой: глубже всего проверены Kepler
> (sm_30) и несколько GGUF-квантов, API и конфиги ещё могут меняться, а на
> нестандартных драйверах возможны шероховатости. Для личных задач и
> экспериментов — вполне; для продакшена сначала прогоните свои модели и
> сценарии.

## Зачем

У старых Kepler-карт (GT 640/740M, K80, …) всё ещё есть полезная пропускная
способность памяти, но новые CUDA toolkit'ы выкинули `sm_30`, а многие движки
требуют Vulkan/Metal/CUDA 12. Этот проект оставляет такие карты рабочими:
чистый C, ручной PTX и загрузчик GGUF — с заделом под другие legacy-GPU.

Всё началось со старого ноутбука и упрямого вопроса: почему GT 740M с 2 ГБ
должна быть бесполезна для локальных LLM? Современные стеки либо не видели
карту, либо еле ползли через Vulkan — поэтому runtime пришлось собирать заново
поверх `libcuda`, PTX и замеров. Движок сделан человеком вместе с ИИ-агентом:
каждое ядро сверялось с эталоном, а не с ощущением «вроде работает».

Движок умеет запускать модели **больше VRAM**. Если модель не влезает целиком,
он выбирает между максимальным суффиксом слоёв, который помещается, и
приоритетной раскладкой: attention/GDN всех слоёв остаются на GPU, FFN
кладутся в оставшуюся VRAM, а не поместившиеся FFN считает CPU. LM-голова
тоже остаётся на GPU, поэтому hidden state едет через PCIe несколько раз за
токен, а не на каждый слой.

Эталонная машина — ноутбук 2012 года: Intel Core i3-3217U (Ivy Bridge,
2 физ. ядра / 4 HT, SSE4.1 + AVX, **без AVX2/FMA**), 8 ГБ RAM и GeForce
GT 740M (GK107, 2 ГБ). На ней стоят Ubuntu 26.04.1 LTS, mainline-ядро
`7.2.6-070206-generic` и кастомная DKMS-сборка драйвера NVIDIA `470.256.02`
(штатный пакет 470 это ядро уже не знает), GCC 15.2. Сборка по умолчанию
рассчитана ровно на эту базу: SSE4.1 на хосте и автоопределение PTX под
локальную GPU. AVX2 и `sm_35` не требуются; Makefile сам запрашивает
compute capability у `libcuda`, а `KLLM_SM` по-прежнему переопределяет цель.

Проверено на этой машине с Qwen3.5-0.8B Q4_K_M:

| метрика | kepler-llm | llama.cpp Vulkan, из коробки | llama.cpp Vulkan, `-b 128 -ub 64` | llama.cpp CPU (4 потока) |
|---|---:|---:|---:|---:|
| decode (ctx≈0, граф) | **21.4 tok/s** (46.8 мс/ток) | 9.5 tok/s | 9.4–9.6 tok/s | 8.12 tok/s |
| prefill, ~1k токенов | **95.3 tok/s** (93.6 на 529) | ~7 tok/s | 61.4 tok/s | — |

21.4 tok/s — это потолок forward-прохода на почти нулевом контексте с
включённым CUDA-графом (`tests/test_logits`, без сэмплера и накладных расходов
CLI). Реальный чат на контексте 2048 даёт 19.3–20.1 tok/s в зависимости от
прогона и тактов, см. таблицу ниже.

Prefill по длине промпта (та же модель, Q4_K_M, KV q8). 529 и 925 токенов —
ctx 2048, 1509 и 5686 — ctx 16384: длиннее контекст здесь не меняет скорость,
важна длина самого промпта.

| токенов | tok/s | |
|---:|---:|---|
| 529 | 93.6 | |
| 925 | 95.2 | пик на средних чанках |
| 1509 | 89.7 | |
| 5686 | 77.1 | длинный контекст |

`kepler benchmark model.gguf` печатает такую таблицу (prefill и decode на
128/512/2048/4096 токенах) для любой модели, так что новую карту можно
сравнить без ручного запуска тестовых бинарей.


Две колонки Vulkan — это два разных сценария. «Из коробки» — дефолтный
`ubatch 512`, на котором Vulkan на Kepler схлопывается: prefill падает до
~7 tok/s на 1k (а на pp256 — до 3.8), и именно так его видит большинство
пользователей, которые просто запускают Ollama или llama.cpp без флагов. Если вручную
поставить `-ub 64`, тот же llama.cpp читает заметно быстрее — 61 tok/s на 1k.
Генерация от `ubatch` не зависит и остаётся ~9.5 tok/s в обоих случаях.

Поэтому честная картина такая: **kepler-llm примерно вдвое быстрее в
генерации при любом конфиге**, в чтении выигрывает у Vulkan «из коробки»
больше чем в 10 раз, а на ~1k токенов ещё и примерно в 1.5 раза быстрее
вручную настроенного llama.cpp (`-ub 64`). Причина архитектурная: плотные
проекции prefill идут плитками по 64 токена, а Vulkan-путь llama.cpp на этой
Kepler-карте слаб; GDN-скан внутри чанка теперь один запуск, но всё ещё идёт
по токенам по порядку, а добавление в KV — по одному токену. Именно это
ограничивает prefill, а не отсутствие рабочего батчевого пути.

Qwen3.5-2B Q4_0 целиком влезает в те же 2 ГБ и выдаёт **10.4–10.5 tok/s**.
LM-голова (248320×1024) идёт на 22.1 ГБ/с — около 90% измеренного потолка
24.6 ГБ/с. Полный профиль: [docs/architecture.md](docs/architecture.md).

Чат и HTTP API, жадная генерация, короткие промпты, контекст 2048:

| путь | модель | prefill | decode |
|---|---|---:|---:|
| `kepler chat` | 0.8B Q4_K_M | 61.6 tok/s | 20.0 tok/s |
| `/api/chat` | 0.8B Q4_K_M | 59.6 tok/s | 19.9 tok/s |
| `/api/generate` (raw) | 0.8B Q4_K_M | 43.9 tok/s | 20.1 tok/s |
| `kepler chat` | 2B Q4_0 | 16.0 tok/s | 10.5 tok/s |
| `/api/generate` (raw) | 2B Q4_0 | 14.4 tok/s | 10.4 tok/s |
| `kepler chat` (CPU, 4 потока) | 0.8B Q4_K_M | ~28 tok/s | ~10 tok/s |

CPU-префилл на этой машине на паритете с llama.cpp, CPU-decode примерно в
1.3× быстрее. Отдельные CPU-замеры — в заметках к релизу и
[docs/history.md](docs/history.md).

CLI и API выдают одинаковый текст при том же промпте, seed и температуре
(сверено побайтово на жадных промптах). Если клиент закрывает streaming-ответ,
генерация останавливается и не блокирует следующий запрос.

## Установка

Требуется Linux x86-64. Для GPU-пути нужен драйвер NVIDIA с `libcuda`
(Kepler или новее); без GPU работает CPU-путь, но медленнее.
**CUDA toolkit не нужен.** Установщик одной командой берёт готовый архив,
если он опубликован в релизе, — тогда нужны только `curl` и `tar`; иначе
собирает из исходников — тогда нужны ещё C-компилятор (`gcc`/`clang`),
`make` и `python3`.

Сборка хоста по умолчанию использует SSE4.1 (любой x86-64 с Nehalem, 2008).
`make baseline` целится в SSE2 и на CPU без SSE4.1 сам переключается на
скалярный путь; `make avx` — сборка под AVX (на эталонном Ivy Bridge
выигрыша нет). При установке из исходников код, не входящий в
runtime-dispatch, собирается с `-march=native`: бинарник всё равно
запускается на той же машине. `KEPLER_NATIVE=0` это отключает. Готовый
архив из релиза остаётся на базовой SSE4.1-сборке и компилятор не требует.
PTX по умолчанию целится в локальную карту:
Makefile спрашивает compute capability устройства `KLLM_DEVICE` (по
умолчанию 0) через `libcuda` и откатывается на `sm_30`. Для новой карты можно явно указать `make SM=61`
(или `KLLM_SM=61 make`).

### Драйвер на новом ядре

Официальный NVIDIA 470.256.02 не собирается на ядрах новее 6.8, а это
последняя ветка с поддержкой Kepler. Сначала нужен патченый драйвер:
готовый установщик с DKMS и патчами для 6.8 – 7.4 живёт отдельно —
[nvidia-470-modern-linux](https://github.com/semenchikpaha/nvidia-470-modern-linux).

Драйвер и движок ставятся двумя командами (между ними — перезагрузка):

```sh
# 1. драйвер: патчи, сборка, DKMS; спросит sudo
git clone --depth=1 https://github.com/semenchikpaha/nvidia-470-modern-linux.git \
  && cd nvidia-470-modern-linux && ./install.sh

# 2. после reboot — движок
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | sh
```

На Debian/Ubuntu вместо шага 1 можно взять `nvidia-tesla-470-driver` из
Sid, на Fedora — `akmod-nvidia-470xx` из RPM Fusion. Secure Boot, X11 и
остальные подробности — в README установщика.

### Одной командой (готовый архив или сборка)

```sh
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | sh
```

Скрипт ставит архив для Linux x86-64 из последнего релиза, если он там есть,
а иначе собирает из исходников. `KEPLER_PREBUILT=0` форсирует сборку,
`KEPLER_TARBALL=./archive.tar.gz` ставит из локального архива (без сети).

По умолчанию ставится в `~/.local`. Для системной установки:

```sh
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | PREFIX=/usr/local sh
```

### Вручную

```sh
git clone https://github.com/semenchikpaha/kepler-llm.git
cd kepler-llm
make -j"$(nproc)"          # сгенерировать PTX + собрать
make install               # PREFIX=~/.local по умолчанию
```

`make install` кладёт бинари и PTX-ядра в `$PREFIX/lib/kepler-llm/` и
симлинкует `kepler`, `chat`, `serve`, `engine`, `tokenize` в `$PREFIX/bin`.
Заодно в меню приложений появляется ярлык «Kepler Chat» (обычный
`kepler chat`) с иконкой `kepler`. Настройки открываются изнутри чата —
кнопкой `settings` в нижней строке или командой `/settings`.

Подробности и диагностика: [INSTALL.md](INSTALL.md).

## Модель

Текстовая LLM читает обычные GGUF с `general.architecture = qwen35`
(семейство Qwen3.5, GPU/CPU/гибрид) или `gemma4` (текстовый бэкбон Gemma 4:
проверен E2B, пока только CPU-путь и experimental; изображения через
`gemma4v` и звук через `gemma4a` `mmproj` подключены). Голосовые модели TTS/ASR — отдельные
ONNX-графы (при необходимости с манифестом `kepler.json`), зрение —
отдельный `mmproj*.gguf`. Модели в
репозиторий и релизный архив не входят. Текстовую модель быстрее всего
скачать так:

```sh
kepler pull qwen3.5-0.8b      # ~533 МБ, хороший дефолт для карты на 2 ГБ
kepler pull --list            # встроенный список
```

`kepler pull` качает с Hugging Face, докачивает после обрыва, проверяет
сигнатуру GGUF и кладёт файл в `[model].dir` (по умолчанию `~/models`).
Можно указать любой файл: `kepler pull hf:owner/repo/file.gguf` или прямую
ссылку `https://`. Встроенный список — `qwen3.5-0.8b`, `qwen3.5-2b` и
`qwen3.5-4b` (4B рассчитан на карту побольше или GPU+CPU offload). Вместе
с каждой встроенной Qwen3.5 скачивается парный vision-проектор
`mmproj-Qwen3.5-<size>-F16.gguf`, поэтому картинки работают сразу.

Что уже лежит в каталоге, показывают `kepler list` и `kepler models` (второй
читает заголовок GGUF и добавляет архитектуру, `ctx`, слои, эмбеддинг и
наличие совместимого `mmproj` для картинок; `--json` — для скриптов). `kepler debug paths|config|agents` печатает пути,
действующий конфиг и режимы чата — удобно приложить к bug report.

Голос и зрение настраиваются отдельно: TTS по умолчанию ищется в
`~/.local/share/kepler/tts/ru_vits` (запасной — `mms_rus`), ASR — GigaAM-v4
из кэша Hugging Face или `~/.local/share/kepler/asr`, vision — `mmproj*.gguf`
рядом с моделью (или в её подкаталогах) либо в
`~/.local/share/kepler/vision` по `kepler.json`; проектор обязан совпадать с
embedding текстовой модели и её архитектурой (`qwen3vl` или `gemma4v`).
Звук Gemma 4 (`gemma4a`) пока доступен только через библиотеку
(`audio_load`/`audio_encode` и `rt_feed_audio`): `mmproj*.gguf` с аудио-башней
берётся по `KEPLER_AUDIO_MMPROJ` или из `~/.local/share/kepler/audio` по
`kepler.json`; WAV обязан быть 16 кГц PCM16 (моно или стерео).
Проверить найденные пайплайны: `tools/model_info --scan
~/.local/share/kepler`; пошагово — [docs/kepler-cli.md](docs/kepler-cli.md)
и [docs/model-manifest.md](docs/model-manifest.md).

Тот же файл можно скачать через Hugging Face CLI:

```sh
pip install -U "huggingface_hub[cli]"

# шаблон include можно поменять на Q5_K_M / Q6_K / Q8_0
huggingface-cli download unsloth/Qwen3.5-0.8B-GGUF \
    --include "*Q4_K_M.gguf" --local-dir models
```

Для 0.8B Q4_K_M нужно примерно 0.7 ГБ VRAM под веса; есть и чисто CPU-режим
(`--n-gpu-layers 0`).

## Запуск

```sh
# интерактивный чат
kepler chat -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf

# один запрос, сырой промпт (без chat-шаблона)
chat -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf --raw --greedy \
     -p "The capital of France is" -n 32

# то же через обёртку: без REPL, только ответ (или -f json для скриптов)
kepler chat -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf -q -p "Привет!"

# HTTP-сервер, совместимый с Ollama/OpenAI (stream и tools)
serve -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf --ctx 4096
```

Проверить хост и выбранный backend:

```sh
kepler doctor ~/models/Qwen3.5-0.8B-Q4_K_M.gguf
kepler info   ~/models/Qwen3.5-0.8B-Q4_K_M.gguf
```

Контекст по умолчанию — **8192 токена**, KV-кэш `q8_0`, плиточный prefill
attention включён. На 2 ГБ это оставляет большой запас. Если хочется занять под контекст
всю свободную VRAM, есть `--ctx auto` (или `ctx = auto` в конфиге): движок
берёт максимальный контекст, который влезает после весов, state и резерва
(по умолчанию 5% VRAM в пределах 64..512 MB), и оставляет ещё 5% на
фрагментацию аллокатора:

```sh
kepler chat model.gguf --ctx auto
```

### Чат: режимы и настройки

`kepler chat` по умолчанию — обычный диалог. Режимы `agent` и `plan` дают
модели локальные инструменты: в `agent` это `read_file`, `list_dir`,
`write_file`, `run_command`, при подключённом vision-проекторе ещё
`view_image` и `screenshot`, а также нативные инструменты рабочего стола
`open`, `volume`, `player`, `brightness`, `notify`, `system_info`,
`list_windows`, `window`, `active_window`, `clipboard_read`,
`clipboard_write`, `type_text`, `press_key` и `mouse`; в `plan` — только
чтение (`read_file`, `list_dir`, `view_image`). `open`
открывает URL/файл/каталог приложением по умолчанию (`xdg-open`/`gio`, без
shell; пути `~/...` и `Desktop/...` раскрываются). `volume` читает и меняет
громкость вывода (`get`, `set N`, `up`/`down`, `mute`/`unmute`/`toggle`)
через `wpctl` или `pactl`. `player` спрашивает статус и управляет активным
медиаплеером MPRIS (`status`, `play`, `pause`, `play-pause`, `next`,
`previous`, `stop`) через `playerctl` и возвращает `Media: <статус> -
<исполнитель> - <трек>`. `brightness` читает и меняет яркость экрана
(`get`, `set N`, `up`/`down`) через `brightnessctl` и возвращает
`Brightness: N%`. `notify` показывает уведомление рабочего стола (`title`,
`body`) через `notify-send` без shell. `system_info` только читает нативные
факты хоста (имя, ОС/ядро, uptime, load, CPU, память/swap, свободное место в
`$HOME`, батарея, местное время) из `uname`/`/proc`/sysfs/`statvfs` без
внешних помощников. `list_windows` только перечисляет
окна (заголовок, класс, id), а `window` управляет ими: `focus` + `match`
(подстрока заголовка или класса), `next`/`prev`, `close` (с `match` или
активное окно). В Hyprland это `hyprctl clients -j` и `dispatch`
(`focuswindow`/`closewindow` по адресу, `cyclenext`, `killactive`), в X11 —
`xdotool` + `xprop` (list/focus/close; `next`/`prev` честно не
поддерживаются). `screenshot target=active` снимает активное окно и честно
сообщает, если доступен только снимок всего экрана; `active_window`,
`list_windows` и `system_info` только читают, а буфер обмена, ввод, запуск `open`,
`volume`, `player`, `brightness`, `notify` и `window` требуют
подтверждения, как запись и команды. Для действий используются уже
установленные консольные помощники (`xdg-open`/`gio`, `wpctl`/`pactl`,
`playerctl`, `brightnessctl`, `notify-send`, `hyprctl`, `xprop`,
`xdotool`, `grim`/`gnome-screenshot`/`spectacle`/`scrot`/`import`/`maim`,
`wl-copy`/`wl-paste`, `xclip`/`xsel`, `wtype`, `ydotool`), а при их
отсутствии возвращается конкретная ошибка. Запись и команды сначала
спрашивают подтверждение:
Enter/`н`/`y` — разрешить один раз, `т`/`n` — отказать, `ф`/`a` — всегда до
конца сессии (работают обе раскладки; `--allow-tools` снимает вопросы для
скриптов, `--auto` подтверждает `ask`-уровень, но не `deny`). Правила
`policy <tool> <pattern> allow|ask|deny` с шаблонами путей и команд
задаются в `chat.conf`, командой `/policy` в чате или флагом
`--policy "..."` на один запуск. В системный промпт `agent`/`plan` подставляются текущий каталог,
дом и каталог рабочего стола (из XDG `user-dirs.dirs`), а инструменты
понимают пути `~/...`, `Desktop/...` и `Рабочий стол/...`.
Переключение — `--mode agent` или `/mode agent`; режим виден в строке
состояния. Смена режима по ходу диалога не сбрасывает контекст: история и
KV-кэш остаются, а на следующем ходе модель получает короткое служебное
примечание и актуальные схемы инструментов.

Если модель не указана и значение по умолчанию не задано, `kepler chat`
сразу открывает выбор модели; выбранная модель записывается в
`~/.config/kepler/chat.conf`. Переключить модель в диалоге — `/model`
(без аргумента откроется выбор) или `/model путь/к/model.gguf`. Команда
`/models` печатает тот же список без открытия пикера: локальные GGUF,
облачные модели `cloud://` из OFM и движки `llama://` сгруппированы, текущая
модель помечена `*`, у облачных указан контекст (`OFM · ctx N`). В
неинтерактивном режиме `/model` без аргумента тоже печатает этот список.
Движок
заменяется прямо в работающем чате: интерфейс, журнал и история остаются
(история заново подаётся в контекст, если помещается). `/ctx` так же
перезагружает движок с новым размером; если путь или размер не изменились,
перезагрузки нет. При ошибке загрузки прежняя модель восстанавливается.
Язык интерфейса — `/lang en|ru`; строки `ctx` и `language` есть и в панели
`/settings`.

Диалоги журналируются на диск: `/sessions` показывает сохранённые сессии,
`/resume` продолжает выбранную (KV-снимок рядом с журналом избавляет от
повторного prefill; `KLLM_CHAT_SNAP=0` отключает снимки, `/sessions clean`
чистит старые). Вместо локального GGUF можно подключить запущенный сервер
llama.cpp: `/model llama://127.0.0.1:8080` (движки на типовых портах
находятся автоматически). Можно подключить и бесплатную облачную модель через
локальный шлюз Our Free Model (OFM): `/model cloud://deepseek-v4.1-flash-free`
(или выбрать её в пикере моделей; шлюз по умолчанию `http://127.0.0.1:18900/v1`,
ключ берётся из `~/.local/share/ofm/settings.json`, можно задать
`KEPLER_CLOUD_URL`/`KEPLER_CLOUD_KEY`). В удалённом/облачном режиме KV-снимков
и `/resume` нет.

Голос: `Ctrl+G` в интерактивном чате — push-to-talk с потоковой
расшифровкой прямо в строке ввода (удерживайте клавишу, пока говорите,
отпустите — запись остановится); `--mic` и `--mic-file FILE.wav` дают
разовый голосовой ввод. Для режима без рук есть `--hands-free` и
`/hands-free [on|off|wake WORD]`: чат записывает фразу до паузы, отвечает,
ждёт окончания озвучки и снова слушает (полудуплекс: на время генерации и
речи микрофон закрыт). Подтверждение инструмента в этом режиме тоже
голосовое: «да», «нет» или «всегда» вместо нажатия клавиши (непонятный
ответ считается отказом). Скажите «стоп»/`stop` или нажмите `Ctrl+C`, чтобы
вернуться к строке ввода; «выход»/`exit` завершает сессию, «повтори»/`repeat`
ещё раз озвучивает последний ответ без нового запроса к модели. Заданное слово
вызова (`wake_word`, например `--wake-word кеплер`) должно начинать каждую
просьбу; пустое слово принимает любую речь. `Ctrl+T` или `/speak last`
озвучивают последний ответ, `--speak-auto` включает озвучку каждого ответа
(по предложениям прямо во время генерации, не дожидаясь конца ответа).
`--asr-list` показывает распознаватели, `--asr-auto-pull` разрешает
скачивание недостающей модели. Зрение подключается флагом `--image`: `--mmproj` или
`KEPLER_VISION_MMPROJ` имеет приоритет, иначе чат ищет совместимый
`mmproj*.gguf` рядом с моделью, в её подкаталогах и в установленной
vision-модели. Ширина проектора сверяется с embedding текстовой модели,
а архитектура проектора — с архитектурой модели (Qwen3.5-VL ↔ `qwen3vl`,
Gemma 4 ↔ `gemma4v`): при несовпадении чат подскажет подходящую модель для
`/model` или `--mmproj`, а не ограничится «no mmproj». В `agent` доступны
`view_image` и `screenshot`.

Параметры чата хранятся отдельно от `kepler.conf`, в
`~/.config/kepler/chat.conf` (системный слой — `/etc/kepler/chat.conf`).
Изменить и сохранить: `/set temp 0.6`; открыть панель: `/settings`,
кнопка `settings` внизу или `kepler chat --settings` без загрузки модели.
Чат при старте проверяет новые релизы на GitHub; когда доступна новая
версия, рядом с номером версии появляется кликабельный значок `↑ vX.Y.Z`.
Клик по нему или команда `/update` обновляют установленную копию (с
подтверждением), `/update check` только сообщает о версии, а
`update_check off` / `KLLM_UPDATE_CHECK=0` отключают проверку.
`Ctrl+P` открывает палитру команд с описаниями, `Shift+Tab` переключает
режимы. Захват мыши включён по умолчанию: колесо и `PgUp`/`PgDn` листают
историю, а перетаскивание в транскрипте выделяет и копирует текст (в буфер
обмена и через OSC 52; `/set mouse off` по-прежнему отключает захват).
Справа показывается панель сессии (название чата, контекст и MCP-серверы),
вывод команд раскрывается кликом, а `Ctrl+B` открывает панель
`Subagents / Shell / Terminals`: вкладка `Shell` и нижняя строка показывают
только выполняющиеся сейчас команды, завершённые остаются карточками в
истории.

Контекст сжимается сам: когда занято `compact_pct` процентов окна (по
умолчанию 90), чат сворачивает старые ходы в короткий конспект, оставляет
последние сообщения дословно и один раз пересобирает KV-состояние. Конспект
извлекающий, а не пересказ моделью, поэтому он детерминирован и не даёт
маленькой модели выдумать факт. `/compact` запускает сжатие вручную,
`/set compact off` выключает автоматику, `/set compact_pct 95` сдвигает
порог.

В режиме `agent` к локальным инструментам можно добавить внешние через MCP
(Model Context Protocol). Серверы описываются в
`~/.config/kepler/mcp.conf`, по строке на сервер: `имя команда` (stdio)
или `имя http://host:port/path` (Streamable HTTP). MCP выключен, пока файла
нет; каждый вызов спрашивает подтверждение, как `write_file` (кроме
`--allow-tools` и уже разрешённого `always`). В `plan` MCP-инструментов нет.
Состояние показывает `/mcp`, список инструментов — `/mcp tools`, перечитать
конфиг — `/mcp reload`, включить/выключить на сессию — `/mcp on|off`.

Раскладка LLM/ASR/TTS задаётся `place` в `kepler.conf`, переменной
`KEPLER_PLACE` или флагом `--place`: `auto`, `voice_gpu`, `voice_cpu`,
`llm_cpu`, `sequential`; в чате её можно переопределить строкой `place` в
`chat.conf` и строкой `layout` в панели настроек. Один CUDA-контекст на
процесс; `serve` держит резидентов в пуле и вытесняет простаивающие по
бюджету RAM/VRAM.

Подробности: [docs/kepler-cli.md](docs/kepler-cli.md).

### systemd user service

Необязательный юнит
[`contrib/kepler-serve.service`](contrib/kepler-serve.service) запускает
установленный бинарь `serve` при входе и перезапускает его после сбоя.
Скопируйте юнит в каталог пользовательских юнитов, замените `CHANGE_ME.gguf`
на путь к модели и при необходимости поменяйте `--port` (и `--ctx`) в
`ExecStart`:

```sh
mkdir -p ~/.config/systemd/user
cp contrib/kepler-serve.service ~/.config/systemd/user/
${EDITOR:-vi} ~/.config/systemd/user/kepler-serve.service
systemctl --user daemon-reload
systemctl --user enable --now kepler-serve
```

Чтобы сервис поднимался после перезагрузки, даже когда вы не вошли в систему,
один раз включите lingering:

```sh
loginctl enable-linger "$USER"
```

В примере используется `--port 11434`, поэтому API доступен по
`http://127.0.0.1:11434`. Если на этой машине уже слушает Ollama, выберите
другой порт (например, `11435` — дефолт kepler) или сначала остановите
Ollama. Статус и логи:
`systemctl --user status kepler-serve`,
`journalctl --user -u kepler-serve -f`.

`serve` по умолчанию слушает `127.0.0.1`. Чтобы открыть его в локальной сети,
задайте `host = 0.0.0.0` в `kepler.conf` или `--host 0.0.0.0`; делайте это
только в доверенной сети и ограничивайте порт файрволом.

## Модели больше VRAM

Если модель влезает, весь forward идёт на GPU. Если нет — движок сам выбирает
между максимальным суффиксом слоёв и приоритетной раскладкой: attention/GDN
всех слоёв остаются на GPU, FFN кладутся в оставшуюся VRAM, а остальные FFN
считает CPU. Флаги не нужны:

```sh
kepler run model.gguf

# или зафиксировать разрез: последние N слоёв на GPU
kepler run model.gguf --n-gpu-layers 20
```

LM-голова остаётся на GPU, поэтому через PCIe за токен едет hidden state и
FFN, оставшиеся на хосте. На GT 740M с 2 ГБ модель f32 на 2.2 ГБ идёт с
20/24 слоями на GPU со скоростью 6.9 tok/s (Ollama на этой же машине —
5.5 tok/s).

## Возможности

- Гибридный forward Qwen3.5: full attention + gated delta-net (GDN).
- Gemma 4 text backbone (experimental, CPU): sliding/full attention с общим
  K/V, PLE, родной chat-template и DSL для tool-calls (`<|tool_call>`).
- Gemma 4 vision (experimental, CPU/GPU): башня `gemma4v` (patch 48, 3×3
  average pooling, проектор с GELU) через отдельный `mmproj`, маркеры
  `<|image>`/`<image|>`; энкодер сам выбирает CPU или GPU по размеру сетки
  патчей (карта — с 256 патч-токенов, `KEPLER_VISION_GPU=1/0` форсирует).
- Gemma 4 audio (experimental, CPU): Conformer-энкодер `gemma4a` со своим
  128-бинным log-mel фронтендом (16 кГц WAV), маркеры
  `<|audio>`/`<audio|>`; API `audio.h` и `rt_feed_audio` (маркеры
  `\x02AUD:путь\x02`), отдельного CLI-флага пока нет.
- Кванты: Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 для матриц, F16/F32 для норм и
  мелких тензоров; типы GGUF перепаковываются в GPU-нативные раскладки при
  загрузке.
- Вся модель на GPU, только CPU или автоматический разрез GPU+CPU для моделей
  больше VRAM (`--n-gpu-layers N` фиксирует разрез).
- Батчевый prefill, CUDA-граф на токен, argmax LM head на устройстве.
- KV-кэш f16 / Q8_0 / Q6_0 / Q4_0 (V); K и V выбираются независимо.
  Q6_0 хранит 6 бит со скейлом на 32 значения: `q6/q6` даёт ~14% меньше
  байт KV, чем Q8_0 (с учётом per-32 скейлов), `q6 K + q8 V` или
  `q8 K + q6 V` — ~7%. Снапшоты
  префикса работают с любым набором форматов. Q6 — только GPU-путь и
  `hd=256`; смешанный режим с q6 K идёт через batched-prefill, без
  tiled-ядра.
- Токенизатор, сэмплер, JSON-грамматика, эмбеддинги.
- Свой ONNX-исполнитель для TTS/ASR/vision на CPU и GPU (без onnxruntime и
  Python): `kepler.json`-манифесты, автопоиск моделей, `tools/onnx_probe`,
  `tools/onnx_run`, `make conform` против ONNX Runtime.
- Речь: нативный TTS (VITS, `ru_vits`/MMS-TTS-RUS) на том же ONNX-исполнителе,
  без onnxruntime и Python; RTF ~1.0 на GT 740M. Озвучка ответов в чате,
  `/v1/audio/speech` (wav/pcm, chunked), `tools/tts_native` (в дереве
  исходников). Новый голос добавляется манифестом `kepler.json` —
  [docs/model-manifest.md](docs/model-manifest.md).
- Распознавание: нативный GigaAM-v4 CTC со своим 64-mel фронтендом; на этой
  карте фраза 4.5 с распознаётся примерно за 1 с (CPU ~5 с), без
  onnxruntime. `Ctrl+G` в чате (потоковая диктовка), `--mic` / `--mic-file`,
  режим без рук `--hands-free` (`/hands-free`, слово вызова `--wake-word`),
  `/v1/audio/transcriptions` и `input_audio` в `/v1/chat/completions`,
  `tools/asr_native` (в дереве исходников).
- Зрение: Qwen3.5-VL и экспериментально Gemma 4 (изображения) через
  отдельный `mmproj*.gguf` (свои энкодеры, без llama.cpp; preview).
  `chat --image фото.png --mmproj mmproj.gguf -p "что здесь?"` (или
  `--image` с установленной vision-моделью). `chat` подбирает `mmproj`
  с той же шириной embedding и архитектурой (`qwen3vl`/`gemma4v`), что у
  текстовой модели, и при несовпадении предлагает подходящую модель.
  Qwen3.5-VL-энкодер сам выбирает CPU или GPU по размеру сетки патчей
  (карта — начиная с 96 патч-токенов; `KEPLER_VISION_GPU=1/0` форсирует
  выбор), эмбеддинги патчей подставляются вместо `<|image_pad|>` с
  mrope-позициями ряд/колонка; interleaved mrope (`rope_sections`) считается
  и на CPU, и на GPU, поэтому текстовая модель Qwen3.5 с картинками идёт по
  обычному выбранному бэкенду. Большие фото перед энкодером уменьшаются до
  131 072 пикселей (примерно 352×352; порог меняется
  `KEPLER_VISION_MAX_PIXELS`), а внимание энкодера идёт блоками запросов на
  GPU и на CPU без квадратичного буфера.
  Энкодер Gemma 4 тоже умеет считать на GPU
  (авто с 256 патч-токенов, та же переменная `KEPLER_VISION_GPU`), но
  текстовая модель Gemma 4 для картинок пока идёт по CPU-пути (`KLLM_CPU=1`
  выставляется только для Gemma 4 mmproj); эмбеддинги идут между
  `<|image>` и `<image|>` без pad-токена. В `agent`-режиме доступны
  `view_image`, `screenshot` (включая `target=active`) и нативные инструменты
  рабочего стола (`open`, `volume`, `player`, `brightness`, `notify`,
  `system_info`, `list_windows`, `window`, `active_window`, буфер обмена,
  ввод текста/клавиш/мыши) под контролем политики доступа.
- Интерактивный чат с режимами `chat`/`agent`/`plan`, локальными
  инструментами, MCP-серверами, автосжатием контекста, журналом и
  `/resume`, удалённым движком llama.cpp, отдельным файлом настроек, голосом,
  мышью и ярлыком в меню приложений.
- HTTP: `/api/generate`, `/api/chat`, `/v1/chat/completions` (stream,
  `tools`, изображения и `input_audio`), `/api/embed`, `/api/embeddings`,
  `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/speech`
  (wav/pcm, chunked), `/v1/models`, `/api/tags`, `/api/ps`, `/api/version`
  (стиль Ollama/OpenAI).
- Без CUDA toolkit и nvcc: PTX генерируется Python-скриптами и
  JIT-компилируется установленным драйвером; ONNX-графы идут через тот же
  исполнитель на своих ядрах.

## Статус

**Рабочий инструмент в активной разработке.** Это не релиз-кандидат, но и не
демо: движок запускает реальные модели на 12-летнем ноутбуке.

Что уже работает практически:

- Qwen3.5-0.8B/2B/4B в GGUF (Q4/Q5/Q6/Q8) — на GPU, CPU или гибридно, когда
  веса не влезают в VRAM; экспериментально Gemma 4 E2B (текст, чат,
  tool-calls и изображения через `mmproj`, в том числе GPU-энкодер зрения)
  с текстовым CPU-путём;
- `serve` как OpenAI/Ollama-совместимый endpoint для скриптов и приложений;
- `kepler chat`: режимы chat/agent/plan, выбор модели, история, настройки,
  MCP-инструменты, автосжатие контекста, журнал/`/resume` и удалённый
  llama.cpp; сохранённые сессии доступны из CLI (`kepler sessions
  list|export|delete`, `--json`), а одноразовый запрос — в JSON
  (`kepler chat -p ... --format json --file ...`);
- нативные TTS/ASR (озвучка ответов и диктовка `Ctrl+G` потоком) и
  preview-зрение Qwen3.5-VL и Gemma 4 через `--image`;
- проверки качества: `make test` сверяет логиты с llama.cpp, отдельные
  тесты покрывают кванты, offload, длинный контекст и HTTP; `make test-fast`
  гоняет модельно-независимый набор.

Где пока сыровато:

- в глубину проверены одно семейство GPU (Kepler, sm_30) и узкий набор
  моделей — на других картах и драйверах возможны сюрпризы;
- API, формат `chat.conf` и набор флагов ещё могут меняться;
- голос и зрение — preview: проверены на `ru_vits`/MMS, GigaAM-v4 и
  Qwen3.5-VL и Gemma 4, но генерации изображений и музыки пока нет, а зрение
  обкатано меньше текста; у Gemma 4 текст и звук только на CPU (звук пока
  библиотечный), хотя башня зрения уже считает и на GPU;
- промышленных гарантий нет: бэкапы, проверка ответов и собственные тесты
  остаются на пользователе.

Движок развивается, а не заморожен: CI собирает проект, гоняет CPU-тесты и
`make memcheck`; за последнее время появились нативный ONNX-исполнитель,
TTS/ASR, preview-зрение, полноэкранный чат, MCP-серверы, автосжатие
контекста, сериализация загрузок моделей, безопасный план VRAM и разбиение
тяжёлых модулей. Журнал изменений и воспроизводимые замеры — в
[docs/history.md](docs/history.md).

Сверено с llama.cpp на том же GGUF и промпте:

| модель | CPU cosine логитов | GPU cosine логитов | жадное продолжение |
|---|---:|---:|---|
| Qwen3.5-0.8B Q4_K_M | 0.99944 (int16: 0.99972) | 0.99970 | ` Paris.` |
| Qwen3.5-2B Q4_0 | 0.99867 | 0.99962 | ` Paris. The capital…` |

`test_matrix` 40/40, `test_fmt` — все тензоры OK. Подробности:
[docs/history.md](docs/history.md), [docs/open-issues.md](docs/open-issues.md).

## Совместимость с железом

Эталон — GT 740M (GK107, `sm_30`, драйвер 470). Движок не привязан к этому
чипу: сборка сама определяет compute capability локальной карты через
`libcuda` и целится в неё, без изменения C-кода; `KLLM_SM` переопределяет
автоопределение. `35` — Tesla K80, `50` — GTX 750 Ti, `52` — GTX 960,
`61` — GTX 1060 / 1080 Ti / P102-100 / P106, `75`/`86` — более новые карты
(с более новым драйвером). На реальном железе здесь регулярно проверяется
только `sm_30`; отчёты с других карт очень приветствуются.

На машине с несколькими GPU `kepler doctor` перечисляет все CUDA-устройства
и отмечает выбранное через `KLLM_DEVICE`. Один процесс по умолчанию ведёт
одну карту (`--device N` или `KLLM_DEVICE=N`); чтобы занять несколько
независимыми репликами, запустите по серверу на карту, каждому свой порт и
модель. Для одной модели на нескольких картах есть **layer split / pipeline**:
`KLLM_DEVICES=0,1` делит слои между перечисленными устройствами (по одному
CUDA-контексту на слот), `KLLM_SPLIT=8,16` задаёт границы слоёв явно, а без
`KLLM_SPLIT` план раскладывается пропорционально свободной VRAM карт
(подходит для смешанного набора). Тензорного параллелизма (TP) нет — на
Pascal/P102 без NVLink он не планируется. Повтор индекса (`KLLM_DEVICES=0,0`)
создаёт виртуальные слоты на одной карте для проверки split-режима.

## Переменные окружения

| переменная | смысл |
|---|---|
| `KLLM_CFG="Q6_K=2:4,Q4_K=4:4"` | launch-конфиг по формату (R:W) |
| `KLLM_CFG_SHAPE=off` | не применять таблицу по форме тензора |
| `KLLM_LAUNCH_PLAN=on\|off` | применить Kepler-таблицу (sm_30) на другой карте / отключить встроенную таблицу |
| `KLLM_AUTOTUNE=off` | не загружать кэш автоподбора launch-конфига |
| `KLLM_AUTOTUNE_FILE=FILE` | явный файл кэша autotune вместо `~/.cache/kepler/autotune-<gpu>-<driver>-<sm>.json` |
| `KLLM_UNROLL=2` | глубина unroll по k при генерации PTX |
| `KLLM_QMOD=lu` | кэш-модификатор загрузки весов (`.lu`/`cg`/`cs`) |
| `KLLM_NOGRAPH=1` | выключить CUDA-граф |
| `KLLM_PROF=1` / `2` | время токена / послойный профиль |
| `KLLM_SM=30` | переопределить автоопределённую цель PTX (`35`/`50`/`52`/`61`/`75`/`86`) |
| `KLLM_DEVICE=N` | индекс CUDA-устройства (по умолчанию 0) |
| `KLLM_DEVICES=0,1` | layer split по списку устройств: по слоту (своему CUDA-контексту) на устройство; повтор индекса (`0,0`) — виртуальные слоты для теста; границы слоёв авто по VRAM |
| `KLLM_SPLIT=8,16` | явные границы слоёв для `KLLM_DEVICES` (n-1 разрез для n слотов, например `12` для `0,0`) |
| `KLLM_NOPIPE=1` | выключить конвейерный prefill layer-split (оставить последовательную передачу между стадиями) |
| `KLLM_SPEC=ngram` | жадный speculative-декод с n-граммными черновиками (`1` — то же самое): `rt_greedy`/`rt_feed` проверяют черновик одним батчем (опционально `KLLM_SPEC_CTX=N`, по умолчанию 4; `KLLM_SPEC_K=N`, по умолчанию 8; токены бит-в-бит как без speculation) |
| `KLLM_SM_PACK=N` | форсировать `kernels/sm_<N>` вместо SM карты |
| `KLLM_KERNELS=DIR` | явный каталог ядер (отключает выбор SM-пакета) |
| `KLLM_GPU_LAYERS=N` | сколько слоёв держать на GPU (`0` = только CPU) |
| `KLLM_STREAM=N` | host-RAM streaming: N слоёв резидентно в VRAM, остальные грузятся по слою из pinned RAM в два VRAM-слота (все слои считает GPU) |
| `KLLM_NO_STREAM=1` | выключить авто-выбор streaming, когда модель не влезает в VRAM (остаётся CPU/GPU-сплит) |
| `KLLM_HOST_RESERVE_MB=N` | сколько RAM оставлять системе в планировщике streaming (по умолчанию 128) |
| `KLLM_HOST_BUDGET_MB=N` | подменить чтение `MemAvailable` для планировщика streaming |
| `KLLM_PREFILL_B=N` | размер CPU-чанка prefill (1..16) |
| `KLLM_GBATCH_B=N` | ширина GPU-батча prefill, по умолчанию 64 (1..64) |
| `KLLM_GBATCH=1/0` | форс GPU-батча prefill |
| `KLLM_CPU_ACCURATE=1` | точный int16-путь CPU GEMV |
| `KLLM_CPU_NO_SIMD=1` | скалярный путь CPU dot (без SSE4.1/SSSE3) |
| `KLLM_THP=1` | `MADV_HUGEPAGE` на mmap весов (на i3-3217U эффекта не дал) |
| `KLLM_HEADER_TIMEOUT=N` | сколько всего секунд даётся на чтение HTTP-заголовков (30) |
| `KLLM_BODY_TIMEOUT=N` | сколько всего секунд даётся на чтение тела HTTP (120) |
| `KLLM_QUEUE_MAX=N` | размер очереди запросов `serve` (8, максимум 32; лишние сразу получают 503) |
| `KLLM_QUEUE_TIMEOUT=N` | сколько секунд запрос может ждать в очереди `serve` (60; 0 — без таймаута) |
| `KLLM_PREWARM=asr,tts,vision` | `serve` прогревает перечисленные опциональные движки после простоя (по умолчанию выкл.; `all` — все три) |
| `KLLM_PREWARM_IDLE_MS=N` | сколько миллисекунд тишины ждать перед фоновым прогревом (по умолчанию 5000) |
| `KLLM_HEAD_Q4=1` | Q4_0-копия tied LM-головы (opt-in, −137 МБ VRAM) |
| `KLLM_DIET_Q4=ffn_down,...` | Q4_0 для перечисленных тензоров только на GPU (по умолчанию выкл.) |
| `KLLM_CHAT_PREFIX=0` | выключить общий кэш system+tools между чат-сессиями |
| `KLLM_CHAT_PREFIX_DIR=DIR` | каталог кэша префикса (по умолчанию `~/.cache/kepler/prefix`) |
| `KLLM_CHAT_SNAP=0` | не писать KV-снимок рядом с журналом (`/resume`) |
| `KLLM_CHAT_SNAP_EVERY=N` | ходов между снимками (по умолчанию 4) |
| `KLLM_MODEL=PATH` | модель по умолчанию для `chat`/`serve` |
| `KEPLER_CONFIG=FILE` | альтернативный путь к `kepler.conf` |
| `KEPLER_PLACE=auto\|voice_gpu\|voice_cpu\|llm_cpu\|sequential` | раскладка LLM/ASR/TTS |
| `KEPLER_RAM_BUDGET_MB=N`, `KEPLER_VRAM_BUDGET_MB=N` | бюджеты пула резидентов `serve` |
| `KLLM_CHAT_CONFIG=FILE`, `KLLM_CHAT_LOG_DIR=DIR` | путь `chat.conf` и каталог журналов сессий |
| `KLLM_UPDATE_CHECK=0` | не проверять новые релизы GitHub при старте чата |
| `KEPLER_UPDATE_URL=URL` | альтернативный адрес ленты релизов для проверки обновлений |
| `KLLM_MCP_CONFIG=FILE` | путь к `mcp.conf` |
| `KLLM_ENGINE_PORTS=8080,18081` | порты поиска удалённых серверов llama.cpp |
| `KEPLER_CLOUD_URL=URL` | базовый URL OpenAI-совместимого облачного шлюза (по умолчанию OFM `http://127.0.0.1:18900/v1`) |
| `KEPLER_CLOUD_KEY=KEY` | ключ облачного шлюза (по умолчанию `forwardKey` из OFM) |
| `KEPLER_TTS_ONNX=PATH`, `KEPLER_TTS_GPU=1/0` | путь к TTS-модели и её бэкенд |
| `KEPLER_ASR_ONNX=PATH`, `KEPLER_ASR_NATIVE=0` | путь к ASR-модели; мостовой `kepler-asr` |
| `KEPLER_ASR_GPU=1/0`, `KEPLER_VISION_GPU=1/0` | бэкенд ASR и vision (CPU/GPU) |
| `KEPLER_VISION_MMPROJ=PATH` | vision-проектор по умолчанию |
| `KEPLER_VISION_MAX_PIXELS=N` | предел пикселей фото перед энкодером Qwen3.5-VL (по умолчанию 131072) |
| `AUDIO_OUT_CMD=CMD` | команда проигрывания PCM (для тестов/своего плеера) |

Полный список переменных, ключей `kepler.conf`/`chat.conf` и путей к
моделям — в [docs/kepler-cli.md](docs/kepler-cli.md).

## Python

`python/kepler` — обёртка на ctypes над той же `libkepler.so` (без
extension-модуля и отдельной сборки):

```python
import sys; sys.path.insert(0, "python")
from kepler import Model, device_info

print(device_info())                # карта 0: имя, SM, VRAM
with Model("model.gguf", n_ctx=4096) as m:
    with m.session(n_ctx=2048) as s:
        print(s.generate("The capital of France is", max_tokens=16))
```

`KEPLER_LIB` указывает на установленную `libkepler.so`; в дереве сборки
она находится сама. После `make install` добавьте
`$(PREFIX)/lib/kepler-llm/python` в `PYTHONPATH` (и
`$(PREFIX)/lib/kepler-llm/lib` в `LD_LIBRARY_PATH`, если префикс не
системный). `make python-test` гоняет CPU-only проверки.

## C++

`include/kepler.hpp` — header-only обёртка C++17 над тем же C API. Хэндлы
move-only, ошибки бросаются как `kepler::Error` с кодом `kl_status`:

```cpp
#include <kepler.hpp>

kepler::Model model("model.gguf");
kepler::Session s(model);
auto ids = s.encode("The capital of France is");
std::string out = s.generate(ids, kepler::sample_params(0.0f), 16);

s.set_timeout(5000);        // 0 — без дедлайна
s.cancel();                 // из другого потока/callback
std::string be = s.backend(); // "cpu" | "cuda" | "hybrid"
kl_caps caps = kepler::device_caps(0);
```

`make test` запускает `tests/test_kepler_cpp` (без GPU и модели), а
`make install` кладёт заголовок рядом с `kepler.h`. `make memcheck` гоняет
быстрые CPU-тесты под valgrind (в CI; локально нужен установленный valgrind).

## Документация

| файл | о чём |
|---|---|
| [docs/kepler-cli.md](docs/kepler-cli.md) | CLI, конфиг, голос, зрение, API |
| [docs/beginner.ru.md](docs/beginner.ru.md) | пошаговая инструкция для новичков |
| [docs/libkepler.md](docs/libkepler.md) | C/C++/Python API библиотеки |
| [docs/architecture.md](docs/architecture.md) | шаг декода, память, граф, профиль |
| [docs/model-manifest.md](docs/model-manifest.md) | `kepler.json`: пайплайн и рёбра как данные |
| [docs/formats.md](docs/formats.md) | форматы квантов, раскладки, бюджет байт |
| [docs/target-model.md](docs/target-model.md) | что движок берёт из GGUF |
| [docs/acceptance.md](docs/acceptance.md) | гейты корректности до замеров tok/s |
| [docs/ptx-kepler.md](docs/ptx-kepler.md) | ловушки sm_30 / PTX / драйвера 470 |
| [docs/open-issues.md](docs/open-issues.md) | известные дефекты и план |

## Участники

Исправления, тесты, замеры и отчёты о железе приходят от сообщества; список —
в [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Участие

PR и issue приветствуются — особенно поддержка других старых GPU, новых
форматов квантования и обходов старых драйверов. Перед PR прочитайте
[CONTRIBUTING.md](CONTRIBUTING.md): корректность важнее цифр скорости.

## Лицензия

MIT — см. [LICENSE](LICENSE). Тот же дух, что у llama.cpp:
используйте, встраивайте, форкайте, поставляйте — и присылайте улучшения назад.
