# ClassificationOfSignalModulation

## Назначение

Учебный проект: сравнение трёх визуальных представлений радиосигнала —
**спектрограммы**, **скалограммы** и **диаграммы созвездия** — для автоматической
классификации видов модуляции свёрточными нейросетями на датасете
**RadioML 2018.01A** (24 вида модуляции, SNR от −20 до +30 дБ).

**Срок сдачи: 25 декабря 2026 г.**

## Установка

Windows 11, PowerShell, Python 3.13 (запускается командой `py`).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

После активации окружения `py` и `python` указывают на `.venv`.

### Linux (Arch)

```bash
sudo pacman -S --needed git python uv nvidia-open nvidia-utils xcb-util-cursor qt6-wayland
uv venv --python 3.13 .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt
```

Дальше вместо `py` — `python`. Шрифт темы «конструктивизм» (Bahnschrift) есть только в Windows,
без него Qt подставит другой. Если окно не открывается под Wayland: `QT_QPA_PLATFORM=xcb python main.py`.

### Готовые веса и данные (без обучения и датасета)

Веса, вероятности на test и сигналы тестовой части лежат в GitHub Release `v1.0`
(около 3,5 ГБ). Скачать и разложить по папкам (Linux или Git Bash):

```bash
bash scripts/fetch_release.sh
```

После этого `python main.py` работает полностью, датасет RadioML не нужен.
Собрать файлы для нового релиза: `bash scripts/make_release.sh` (пишет в `../release`).

## Датасет

Нужен файл `GOLD_XYZ_OSC.0001_1024.hdf5` (21,4 ГБ) из RadioML 2018.01A.
Положите его в `data/raw/` вместе с `classes-fixed.json`:

```
data/raw/GOLD_XYZ_OSC.0001_1024.hdf5
data/raw/classes-fixed.json
data/raw/LICENSE.TXT
```

Скачать можно с Kaggle (датасет `pinxau1000/radioml2018`), нужен токен в `~/.kaggle/`:

```powershell
kaggle datasets download pinxau1000/radioml2018 -p data/raw
```

затем распаковать архив в `data/raw/` и удалить его. Для работы нужно около 45 ГБ
свободного места (архив + распакованный файл). Содержимое `data/raw/` и `data/cache/`
в git не попадает.

Внимание: порядок классов — по `classes-fixed.json`, а не по `classes.txt`
(в `classes.txt` он неверный). Список классов задан в `source/config.py`.

## Приложение

```powershell
py main.py
```

Две вкладки:

- **Сигнал и классификация.** Сигнал из тестовой части RadioML (модуляция, SNR, номер сигнала)
  или из генератора (модуляция, SNR, сдвиг частоты и фазы, seed, вид аналоговых сигналов).
  Спектрограмма, скалограмма, созвездие и плотность I/Q рядом, сигнал во времени; ответы пяти
  моделей (три базовые, объединённая, эталон на I/Q): класс, уверенность, второй вариант,
  точность модели на test при этом SNR, время работы; вероятности всех классов у всех моделей;
  общий вывод с предупреждениями. Ползунок SNR обновляет всё сразу (~55 мс на сигнал на GPU).
- **Итоги исследования.** Точность от SNR для всех моделей, таблица accuracy и macro F1,
  матрица ошибок с выбором модели и уровня SNR.

Нужны веса в `checkpoints/`; для режима «тестовая часть» — `data/cache/iq_raw.npy` и
`data/splits/split.npz`; для итогов — `results/evaluation/test/` (`py -m scripts.run_eval --part test`).

## Запуск скриптов

Все скрипты запускаются из корня проекта как модули:

```powershell
py -m scripts.check_dataset                 # формы массивов, SNR, число сигналов; results/classes_check.png
py -m scripts.make_split                    # разбиение train/val/test -> data/splits/split.npz
py -m scripts.build_cache --limit 2000      # пробный расчёт (пишет data/cache/<имя>_trial.npy)
py -m scripts.build_cache                   # полный кэш трёх основных представлений
py -m scripts.build_cache --rep iq_density  # вспомогательное представление
py -m scripts.build_cache --rep spectrogram scalogram constellation iq_density   # все четыре
py -m scripts.build_cache --rep scalogram --workers 8
py -m scripts.show_representations          # results/representations.png и representations_snr.png
py -m scripts.validate_representations      # проверка на настоящих данных -> results/validation/
py -m scripts.save_docs_images              # иллюстрации для документации -> docs/images/
py -m scripts.run_train --queue             # обучение всех моделей (docs/models.md)
py -m scripts.run_eval --part test --analyze-only   # метрики и графики оценки -> results/evaluation/test/
py -m scripts.validate_generator            # сходство генератора с датасетом по моделям (docs/generator.md)
```

## Тесты

```powershell
py -m tests.test_transforms                 # 22 теста преобразований на синтетических сигналах
py -m tests.test_generator                  # 10 тестов генератора сигналов
```

Тесты не требуют датасета: генерируют сигналы с известной частотой, модуляцией, тактовым
сдвигом и SNR и проверяют оси, ширину полосы, оценку SNR, выбор отсчётов созвездия и т. д.
Результаты тестирования и проверки на настоящих данных — в [docs/testing.md](docs/testing.md).

Подвыборка: по `SAMPLES_PER_CELL = 1024` сигнала на каждую пару (класс, SNR),
то есть 24 × 26 × 1024 = 638 976 сигналов, деление 70/15/15 внутри каждой пары
(717 / 154 / 153 на пару; train 447 408, val 96 096, test 95 472).
Кэш одного представления — uint8 (638 976, 64, 64), 2,6 ГБ (все четыре — около 10,5 ГБ).
На 16 ядрах скалограмма считается около 8 минут, остальные представления — меньше минуты каждое.

## Представления

Все изображения 64×64, uint8, мощность сигнала перед преобразованием нормируется к 1.
Основные представления (`config.REPRESENTATIONS`) — первые три; `iq_density` —
вспомогательное (`config.EXTRA_REPRESENTATIONS`), для сравнения с `constellation`.

| Представление | Как считается |
|---|---|
| `spectrogram`   | STFT: 64 окна Ханна по 64 отсчёта, равномерно внутри сигнала (шаг ≈ 15.2, без дополнения по краям); мощность в дБ; частота по вертикали (положительные сверху), время по горизонтали |
| `scalogram`     | CWT `cmor1.5-1.0`, 64 масштаба 2…64 (геометрически), отдельно I и Q, мощности складываются; усреднение по времени до 64 столбцов; дБ; мелкие масштабы (высокие частоты) сверху |
| `constellation` | Один отсчёт на символ: из `z[k::8]` (`SAMPLES_PER_SYMBOL = 8`) берётся сдвиг k с максимальной средней мощностью, 128 точек; 2D-гистограмма I/Q в квадрате [−2.5, 2.5], 64 бина, `log1p`; ось Q вверх |
| `iq_density`    | Та же гистограмма, но по всем 1024 отсчётам (вместе с переходами между символами) |

`results/classes_check.png` — созвездия всех 24 классов при +30 дБ;
`results/representations.png` — 6 классов × 4 представления при +30 дБ;
`results/representations_snr.png` — QPSK при −10…+30 дБ × 4 представления.

## Структура

```
main.py               точка входа приложения (py main.py)
requirements.txt      зависимости
source/               библиотечный код
  config.py           ВСЕ настройки: пути, классы, SNR, разбиение, параметры преобразований
  transforms.py       сигнал -> изображения 64x64 (спектрограмма, скалограмма, созвездие, плотность I/Q)
  dataset.py          чтение HDF5, разбиение по (класс, SNR), ImageDataset для DataLoader
  models.py           архитектуры сетей
  train.py            обучение
  evaluate.py         оценка на test: метрики, ансамбли, TTA, Мак-Немар, графики
  generator.py        генератор сигналов 24 классов, как в RadioML (docs/generator.md)
  inference.py        классификация произвольных сигналов обученными ансамблями
scripts/              запускаемые скрипты (py -m scripts.<имя>)
  check_dataset.py    проверка файла датасета
  make_split.py       построение разбиения
  build_cache.py      расчёт кэша изображений
  show_representations.py   обзорные картинки представлений
  validate_representations.py   проверка представлений на настоящих данных
  save_docs_images.py       иллюстрации в docs/images
  run_train.py, run_eval.py   обучение и оценка моделей
  validate_generator.py       проверка генератора обученными моделями
ui/                   графическое приложение (PyQt6 + pyqtgraph)
  main_window.py      окно с двумя вкладками
  signal_tab.py       сигнал, представления, ответы моделей, общий вывод
  results_tab.py      итоги: кривые точности, таблица метрик, матрица ошибок
  worker.py           расчёты в отдельном потоке (выполняется последний запрос)
  data.py, widgets.py источники сигналов и итогов; виджеты изображений и тепловых карт
notebooks/            исследовательские блокноты
data/raw/             исходный HDF5 (не в git)
data/cache/           кэш изображений <представление>.npy (не в git)
data/splits/          split.npz — номера сигналов и части train/val/test
checkpoints/          веса моделей (не в git)
tests/                тесты (py -m tests.test_transforms, py -m tests.test_generator)
results/              графики и таблицы результатов (validation/ — проверка представлений)
docs/                 документация: status.md — состояние проекта, models.md — модели, testing.md — отчёт о тестировании, generator.md — генератор, images/ — иллюстрации
resources/            ресурсы приложения
```
