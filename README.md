# Обнаружение ошибочных меток в обучающей выборке

Проект ВКР: исследование методов поиска ошибочных (зашумлённых) меток в обучающей выборке.
Основной вклад — **SEI (Signed Entropy Integral)** — знаковая энтропия, накопленная по траектории
обучения нейросети. SEI сравнивается с **Cleanlab**, small-loss и набором out-of-fold (OOF) сигналов
подозрительности на Fashion-MNIST и CIFAR-10 (искусственный симметричный шум), а также на CIFAR-10N
(реальный человеческий шум).

Кратко об идее SEI. Для каждого объекта на каждой эпохе `e` считается энтропия распределения
вероятностей классов `H_i^(e)`; если предсказание совпадает с записанной меткой, энтропия берётся
со знаком «+», иначе — со знаком «−». Сумма по эпохам — это `SEI_i`, а рейтинг подозрительности —
`Score_i = -SEI_i` (чем больше, тем подозрительнее метка). Варианты метода отличаются источником
вероятностей: Softmax от логитов, Softmax от косинусных сходств с прототипами классов в пространстве
`features` (64-мерный или 512-мерный вектор) или `logits` (K-мерный), с температурой `tau` (она же `T`).

## Структура проекта

```text
ВКР/
├── README.md
├── requirements.txt
├── ResNet18_SEI_Cleanlab_5k.ipynb   # основной эксперимент: ResNet-18, сбалансированные 5 000 + 5 000, 3-fold OOF, SEI vs Cleanlab
├── SEI-research5.0.ipynb            # этап 8: SEI, прототипы, подбор tau, Auxiliary Class, CIFAR-10
├── OOF-methods.ipynb                # этапы 1–7, 9, 10: базовые OOF-методы, CIFAR-10N, очистка, FashionCNN
├── OOF-methods.zip                  # локальные архивы ноутбуков (в git не входят)
├── SEI-research5.0.zip
├── data/                            # датасеты; содержимое каталога в git не входит
│   ├── .gitkeep
│   ├── CIFAR-10_human.pt            # шумные метки CIFAR-10N, скачивается вручную
│   ├── cifar-10-python.tar.gz
│   ├── cifar-10-batches-py/
│   └── FashionMNIST/
├── results_vkr/                     # CSV и графики SimpleCNN/SEI; содержимое в git не входит
│   ├── .gitkeep
│   └── resnet18_5k/                 # результаты эксперимента на ResNet-18
└── src/
    ├── __init__.py
    ├── data.py                      # загрузка MNIST / Fashion-MNIST и подвыборок
    ├── training.py                  # обучение SimpleCNN, предсказания, метрики качества
    ├── utils.py                     # set_seed, get_device
    ├── resnet18_experiment.py       # полный пайплайн ResNet-18: сплиты, шум, 3-fold OOF, Cleanlab, подбор tau/T
    └── models/
        ├── __init__.py
        ├── cnn.py                   # SimpleCNN
        ├── fashion_cnn.py           # FashionCNN и count_trainable_parameters
        └── resnet18.py              # ResNet18WithFeatures
```

Ноутбуки сами находят корень проекта: поднимаются по каталогам вверх, пока не найдут `src/`,
и добавляют корень в `sys.path`. Поэтому в VS Code нужно открывать именно корневую папку проекта,
а не отдельный файл ноутбука.

## Установка

Проект проверялся на Python 3.13 с CUDA-сборкой PyTorch (torch 2.15.0+cu132, torchvision 0.29.2+cu132).

1. Установите CUDA-сборку `torch` и `torchvision` через официальный селектор:
   https://pytorch.org/get-started/locally/
2. Установите остальные зависимости:

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` содержит `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `cleanlab`, `ipykernel`,
`jupyter`. **Сам `torch` в нём не указан** — его нужно поставить отдельно шагом 1, иначе будет
установлена CPU-сборка, а эксперименты не запустятся: во всех ноутбуках `REQUIRE_CUDA = True`,
и при отсутствии CUDA выполнение останавливается в начале с понятной ошибкой.

### Открытие в VS Code

1. **File → Open Folder** → выберите корень проекта (папку, где лежат `src/` и `README.md`).
2. Откройте нужный ноутбук и выберите интерпретатор, в котором установлены `torch` (CUDA-сборка)
   и зависимости из `requirements.txt`.
3. Выполняйте ячейки сверху вниз (или **Run All**). Порядок между ноутбуками важен только для
   этапов 9–10 в `OOF-methods.ipynb`.

## Данные

- **Fashion-MNIST и MNIST** (`torchvision.datasets`) скачиваются автоматически в `data/`.
- **CIFAR-10** скачивается автоматически в `data/` (`cifar-10-batches-py/`).
- **CIFAR-10N** нужен только для этапа 6 в `OOF-methods.ipynb`: файл `CIFAR-10_human.pt` лежит
  в репозитории https://github.com/UCSC-REAL/cifar-10-100n и должен быть положен в `data/`
  (путь можно переопределить переменной окружения `CIFAR10N_FILE`). Используются ключи
  `clean_label` (опорные чистые метки) и `aggre_label` (шумные метки).

Каталоги `data/` и `results_vkr/` исключены из git (`.gitignore`), в репозитории остаются только
`.gitkeep`. Архивы `*.zip` также не отслеживаются.

## Запуск экспериментов

Ноутбуки различаются протоколом и моделью, и каждый можно запускать отдельно — кроме этапов 9–10
в `OOF-methods.ipynb`, которым нужен `replicate_cache` из `SEI-research5.0.ipynb` (см. ниже).

### 1. `ResNet18_SEI_Cleanlab_5k.ipynb` — основной эксперимент

Из 50 000 обучающих изображений выбираются непересекающиеся сбалансированные train и validation
по 500 объектов каждого из 10 классов (5 000 + 5 000); в оба набора независимо добавляется
симметричный шум, качество классификации проверяется на чистом тесте. Для сравнения методов
обучаются общие 3-fold OOF-модели: каждый оцениваемый train-объект исключён из обучения модели,
которая формирует для него траекторию. Cleanlab и SEI используют предсказания одних и тех же
fold-моделей, поэтому сравнение корректно.

| Параметр | Значение |
|---|---|
| Датасеты | FashionMNIST и CIFAR10 |
| Модель | ResNet-18 с нуля (без ImageNet), stem 3×3/stride 1, max-pool отключён, classifier `Linear(512, 10)` |
| Train / validation / test | 5 000 (500/класс) / 5 000 (500/класс) / полный тест |
| Шум | симметричный, `NOISE_RATE = 0.40` |
| OOF | 3 фолда, 100 эпох, batch 128, Adam, lr 1e-3, weight_decay 1e-4, seed 42 |
| Сетка температур | 27 значений: `2/2^i` (i=0..7) и от 4 до 1 048 576 |

Для подбора `tau` прототипов и температуры `T` в `Softmax(logits / T)` используется одна и та же
сетка; параметр выбирается по среднему по фолдам validation AP, порог по F1 — на validation,
а итоговые метрики считаются на OOF-оценках train. `T = 1` остаётся контрольным вариантом
(исходный Softmax). Для каждого датасета выполняются 2 контрольных обучения (чистые и шумные метки)
и 3 OOF-обучения. За счёт небольшого train этот ноутбук выполняется быстрее остальных
и воспроизводится наиболее стабильно.

### 2. `SEI-research5.0.ipynb` — этап 8: устройство SEI и подбор tau

Основная часть — Fashion-MNIST, `SimpleCNN`, 50 000 обучающих объектов, симметричный шум 10 %,
отдельная валидация из 3 000 объектов для подбора `tau` и F1-порога, полный тест (10 000).
`SEI_EPOCHS = 100`, `FOLDS = 3`, `SEED = 123`, `TAU_GRID` до 65 536.

> **Отличие протокола.** В этапе 8.4 SEI считается по траектории модели, обученной на всех
> train-объектах, а Cleanlab получает вероятности OOF-моделей. Это делает сравнение в этой
> таблице неравноправным (SEI видит объекты, на которых обучалась его модель), поэтому
> корректное сравнение «на равных» даёт именно `ResNet18_SEI_Cleanlab_5k.ipynb`.

В ноутбуке реализованы и сравнены варианты:

- `SEI (softmax logits)` — Softmax от логитов, `tau = 1`;
- `SEI прототипы [features]` и `[logits]` — прототипы классов по нормированным эмбеддингам,
  косинусное сходство, Softmax с `tau`; есть вариант `LOO` (leave-one-out);
- `SE@last` / `SE@middle` — знаковая энтропия только последней / средней эпохи;
- `EI без знака` — обычная энтропия без проверки совпадения с меткой;
- `Auxiliary Class` — SEI по K+1 прототипам с вспомогательным классом «подозрительные»
  и автоматическим порогом по среднему SEI якорных объектов (с LOO и без).

Этап 8.6 — отдельный контролируемый эксперимент на CIFAR-10: 45 000 train / 5 000 validation /
10 000 test, симметричный шум 10 % независимо на train, validation и test; `tau` и порог выбираются
на validation и без изменений применяются к test.

### 3. `OOF-methods.ipynb` — этапы 1–7, 9, 10: базовые методы и очистка

Fashion-MNIST, 50 000 обучающих объектов, симметричный шум 20 %, `SimpleCNN`, 3 фолда ×
ансамбль из 3 моделей, 50 эпох OOF. Сравниваются:

- `Cleanlab` (`1 - label_quality`), `Small-loss (OOF)`;
- три OOF-сигнала: `Dynamics` (насколько уверенно модель предсказывает записанную метку по эпохам),
  `KNN` (согласие с метками ближайших соседей), `Ensemble agreement` (голосование моделей);
- `Combined (D+K+E)` и абляции без одного из сигналов.

Далее — этап 6 (CIFAR-10N, `aggre_label`, 50 000 train / 1 000 test), этап 7 (короткая очистка),
этап 9 (повторная очистка после 50 эпох: исправление top-K и удаление top-K по рейтингам
Combined и Cleanlab против исходных шумных меток и чистых меток как эталона) и этап 10
(сравнение с `FashionCNN`).

Переключатели этапов находятся в ячейке с настройками: `RUN_LEGACY_OOF`, `RUN_LEGACY_CLEANING`,
`RUN_CLASSIFIER_COMPARISONS`. В текущей версии в ячейке настроек этапа 6 стоит `RUN_CIFAR10N = False`,
а этап 7 отключён (`RUN_STAGE7_CLEANING = False`): соответствующие результаты в `results_vkr/`
сохранены от предыдущих запусков. Константа `RUN_SEI_CIFAR10N` объявлена, но в текущей версии
ноутбука не используется — таблицы `results_sei_cifar10n*.csv` получены более ранним запуском.

> **Важно.** Этапы 9 и 10 используют `replicate_cache` — он создаётся в этапе 8.4 ноутбука
> `SEI-research5.0.ipynb`, а не в `OOF-methods.ipynb`. Чтобы эти этапы отработали, оба ноутбука
> нужно выполнить в одном ядре (или заранее подготовить `replicate_cache`). Иначе этап 10
> останавливается с `RuntimeError: Сначала выполни этап 8.4...`.

## Результаты

Значения ниже взяты из CSV в `results_vkr/`. Конфигурации разных ноутбуков различаются
(модель, размер выборки, уровень шума), поэтому **сравнивать числа между ноутбуками напрямую нельзя** —
внутри каждой таблицы условия одинаковые.

### ResNet-18, сбалансированные 5 000 + 5 000, шум 40 %, seed 42

Качество классификации на чистом тесте (обучение на 5 000 объектов):

| Датасет | Чистые метки | Шумные метки |
|---|---|---|
| FashionMNIST | 0.8908 | 0.5526 |
| CIFAR-10 | 0.7664 | 0.3913 |

Обнаружение ошибочных меток (OOF, N = 5 000, ошибочных меток 2 000):

| Метод | FashionMNIST AP | FashionMNIST P@K | CIFAR-10 AP | CIFAR-10 P@K |
|---|---|---|---|---|
| SEI (Softmax logits, tuned T = 256) | **0.9568** | 0.915 | **0.8325** | 0.770 |
| SEI прототипы [features] | 0.9491 | 0.912 | 0.8104 | 0.777 |
| SEI прототипы [logits] | 0.9488 | 0.908 | 0.8182 | 0.772 |
| SEI (Softmax logits, T = 1) | 0.8943 | 0.880 | 0.7202 | 0.699 |
| Cleanlab | 0.8169 | 0.766 | 0.6378 | 0.619 |

Температура/`tau` заметно улучшает SEI: ожидаемый validation AP SEI (Softmax logits) растёт
с 0.723 (T = 1) до 0.831 (T = 256) на CIFAR-10 и с 0.890 до 0.960 на Fashion-MNIST.

В `results_vkr/resnet18_5k/` также сохранены прогоны этого эксперимента для шума 10 % и 20 %
(файлы `*_noise0.10_*` и `*_noise0.20_*`); в таблице выше приведён текущий конфиг `NOISE_RATE = 0.40`.

### SimpleCNN, 50 000 объектов, шум 10 %, seed 123 (этап 8.4)

| Метод | Precision@K | Average Precision | ROC-AUC |
|---|---|---|---|
| Cleanlab | 0.906 | **0.9498** | 0.9938 |
| SEI прототипы [logits] | 0.879 | 0.8912 | 0.9901 |
| SEI прототипы [features] | 0.633 | 0.6259 | 0.9632 |
| SEI (softmax логитов) | 0.622 | 0.6069 | 0.9602 |
| Auxiliary Class [logits] | 0.514 | 0.5200 | 0.9444 |
| SE@last (softmax) | 0.525 | 0.5022 | 0.9319 |
| SE@middle (softmax) | 0.383 | 0.4201 | 0.9236 |
| EI без знака (softmax) | 0.147 | 0.1306 | 0.5922 |

### OOF-методы на искусственном шуме 20 % (этапы 3–5)

| Метод | Precision@K | Average Precision | ROC-AUC |
|---|---|---|---|
| Dynamics | 0.936 | **0.9814** | 0.9947 |
| Ablation: without E | 0.941 | 0.9804 | 0.9949 |
| Cleanlab / Small-loss (OOF) | 0.943 | 0.9786 | 0.9949 |
| Combined (D+K+E) | 0.899 | 0.9731 | 0.9928 |
| Ablation: without K | 0.873 | 0.9693 | 0.9914 |
| KNN | 0.917 | 0.9443 | 0.9905 |
| Ablation: without D | 0.876 | 0.9413 | 0.9885 |
| Ensemble agreement | 0.828 | 0.8136 | 0.9675 |

### CIFAR-10N, реальный шум (`aggre_label`)

| Метод | Precision@K | Average Precision | ROC-AUC |
|---|---|---|---|
| Cleanlab | 0.470 | **0.4622** | 0.8711 |
| Small-loss (OOF) | 0.470 | 0.4622 | 0.8711 |
| Combined (D+K+E) | 0.408 | 0.4286 | 0.8598 |
| Dynamics | 0.449 | 0.4460 | 0.8566 |
| KNN | 0.438 | 0.3675 | 0.8575 |
| SEI (softmax логитов) | 0.374 | 0.3268 | 0.8091 |
| SEI прототипы [logits] | 0.391 | 0.3033 | 0.8246 |
| SEI прототипы [features] | 0.285 | 0.2515 | 0.8070 |

На реальном шуме CIFAR-10N SEI уступает Cleanlab; на контролируемом CIFAR-10 с SimpleCNN
(шум 10 %, 45 000/5 000/10 000) Cleanlab также впереди: AP 0.7392 против 0.4317 (SEI прототипы
[logits]), 0.3618 ([features]) и 0.2508 (SEI Softmax logits).

### Польза очистки (этапы 9 и 10, Fashion-MNIST, seed 42)

SimpleCNN (этап 9): исходные шумные метки 0.8975, исправление по Cleanlab 0.9009, эталон чистых
меток 0.9078.
FashionCNN (этап 10, шум 20 %): исходные шумные метки 0.8723, удаление top-K по Cleanlab 0.9100,
эталон 0.9133.
Прирост от очистки небольшой и не достигает качества обучения на чистых метках ни в одном варианте.

> У этапа 9 метки берутся из `replicate_cache`, созданного в этапе 8.4 `SEI-research5.0.ipynb`
> (там `NOISE_RATE = 0.10`), хотя столбец `noise_rate` в CSV записывает константу из
> `OOF-methods.ipynb` (0.20). При интерпретации этих строк ориентируйтесь на конфигурацию этапа 8.4.

### Основные выводы

- Предложенный SEI работает, но требует калибровки: подбор `tau` для прототипов и температуры `T`
  для Softmax заметно улучшает качество, без настройки SEI слабее.
- На сбалансированных выборках по 5 000 объектов с ResNet-18 и высоким шумом (40 %) SEI
  превосходит Cleanlab по AP и Precision@K на обоих датасетах.
- На больших выборках SimpleCNN (50 000 объектов) и на реальном шуме CIFAR-10N Cleanlab
  остаётся сильнее; простые OOF-сигналы (Dynamics, small-loss) близки к Cleanlab.
- Комбинирование трёх OOF-сигналов не даёт выигрыша над лучшим одиночным сигналом,
  а `Ensemble agreement` — самый слабый сигнал.
- `Auxiliary Class` и варианты без накопления по эпохам (`SE@last`, `SE@middle`, `EI` без знака)
  уступают полному SEI: вклад даёт именно накопление знаковой энтропии по траектории обучения.

## Куда сохраняются результаты

Ноутбуки создают каталоги `results_vkr/` и `results_vkr/resnet18_5k/` самостоятельно.

**`ResNet18_SEI_Cleanlab_5k.ipynb`** → `results_vkr/resnet18_5k/`:

- `{dataset}_resnet18_classifier_quality_noise{rate}_seed{seed}.csv` — качество на чистом тесте;
- `{dataset}_resnet18_sei_cleanlab_noise{...}.csv` — итоговое сравнение SEI и Cleanlab (AP, P@K,
  F1, ROC-AUC);
- `{dataset}_resnet18_tau_tuning_noise{...}.csv` — AP по сетке `tau` и фолдам;
- `{dataset}_resnet18_temperature_tuning_noise{...}.csv` — AP по сетке `T` с разбросом по фолдам;
- `{dataset}_resnet18_temperature_optima_noise{...}.csv` — выбранные температуры и статистика;
- `{dataset}_resnet18_temperature_analysis_noise{...}.png` — график AP от температуры.

**`SEI-research5.0.ipynb`** → `results_vkr/`: `tau_validation_{auprc,f1,precision,recall}.png`,
`results_tau_tuning.csv`, `results_tau_tuning_runs.csv`, `results_tau_reference_metrics.csv`,
`results_sei_detection.csv`, `results_auxiliary_threshold_fashion.csv`,
`results_cifar10_tau_validation.csv`, `results_cifar10_validation_comparison.csv`,
`results_cifar10_detection_comparison.csv` (он же `results_cifar10_sei_detection.csv`),
`results_cifar10_selected_thresholds.csv`, `results_cifar10_cnn_quality.csv`,
`cifar10_tau_validation_{auprc,f1}.png`.

**`OOF-methods.ipynb`** → `results_vkr/`: `results_detection_synthetic.csv`,
`results_detection_cifar10n.csv`, `results_cleaning_repeats.csv`, `results_cleaning_summary.csv`,
`cnn_quality_{runs,summary}.csv`, `fashion_cnn_quality_{runs,summary}.csv`,
`fashion_cnn_cleaning_{runs,summary}.csv`, `architecture_quality_{comparison,summary}.csv`,
`cleaning_architecture_{comparison,summary}.csv`; от ранних версий остались
`results_sei_cifar10n*.csv` и `results_auxiliary_threshold_cifar10n.csv`.

## Ограничения и замечания

- **Нужна CUDA.** Все три ноутбука запускаются с `REQUIRE_CUDA = True` и без GPU не стартуют.
  Обучение ResNet-18 на 5 000 объектов (2 контрольных обучения и 3 OOF-обучения по 100 эпох)
  и эксперименты на 50 000 объектах занимают существенное время; для повторов удобнее начинать
  с `ResNet18_SEI_Cleanlab_5k.ipynb`.
- **Precision@K** использует известное число искусственно испорченных меток и пригоден только
  в контролируемом эксперименте; на реальных данных `K` неизвестно. Average Precision и ROC-AUC
  от `K` не зависят.
- **Пороги.** Там, где считается F1, порог выбирается на validation (или на усреднённых по фолдам
  validation оценках) и затем применяется без перенастройки; маска истинных ошибок используется
  только для оценки.
- **Разные протоколы.** `OOF-methods.ipynb` и `SEI-research5.0.ipynb` считают на 50 000 объектах
  с 10–20 % шума, `ResNet18_SEI_Cleanlab_5k.ipynb` — на 5 000 объектов с 40 % шума. Числа из разных
  ноутбуков несопоставимы между собой.
- **Воспроизводимость.** Задаются seed для `random`, `numpy`, `torch`, `torch.cuda`,
  включаются `cudnn.deterministic = True` и `cudnn.benchmark = False`, поэтому повторы на одном
  и том же GPU стабильны; на другом оборудовании возможны небольшие отличия.
- **Git.** `data/` и `results_vkr/` исключены, поэтому после клонирования датасеты скачиваются
  заново, а результаты появляются только после запуска ноутбуков. `CIFAR-10_human.pt` нужно
  скачать вручную.
