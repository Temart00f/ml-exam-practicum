[← Все темы](../README.md) · [Ноутбук](../07_Models.ipynb)

# Практикум · редкий класс, настройка и разбор ошибок

**Содержание**

- [1. Первичный анализ и наивная модель](#s1)
- [2. Сравнение моделей на одинаковых фолдах](#s2)
- [3. Подбор настроек через Optuna](#s3)
- [4. Порог, стоимость и калибровка](#s4)
- [5. Gain, Lift и ограничение на число проверок](#s5)


**Условие.** Сервис проверяет заявки. Класс 1 — заявка с нарушением. Пропущенное нарушение стоит 10 условных единиц, лишняя проверка стоит 1. Требуется выбрать модель, обосновать порог и объяснить ошибки. Для другого задания замените стоимость и смысл положительного класса.

Структура соответствует практикуму Pracs5. Сначала фиксируем метрики, затем создаём модели через функцию, проверяем одинаковые фолды и только после выбора открываем тест. Здесь sklearn отвечает за модели и метрики, Optuna за поиск, XGBoost за бустинг.

<a name="s1"></a>


## 1. Первичный анализ и наивная модель

Из ста заявок примерно девять содержат нарушение. Если всегда отвечать «всё в порядке», можно получить около 91% правильных ответов и при этом пропустить каждое нарушение.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.dummy import DummyClassifier

SEED = 42
X, y = make_classification(
    n_samples=1200,
    n_features=8,
    # Пять признаков участвуют в формировании сигнала напрямую.
    n_informative=5,
    # Задаём приблизительные доли классов до случайного шума в метках.
    weights=[0.91, 0.09],
    # Увеличиваем разделение центров классов в искусственных данных.
    class_sep=1.1,
    random_state=SEED,
)
# Создаём по одному именованному столбцу для каждого входа.
df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
df["class"] = y
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    # Убираем правильный ответ из таблицы, которую увидит классификатор.
    df.drop(columns="class"),
    df["class"],
    # Откладываем четверть заявок для однократной итоговой проверки.
    test_size=0.25,
    # Сохраняем долю редких нарушений в обеих частях.
    stratify=df["class"],
    random_state=SEED,
)
display(y_train.value_counts(normalize=True).mul(100).round(2))
```

```text
class
0    90.44
1     9.56
Name: proportion, dtype: float64
```

### Выбор метрики
Как в задаче с ядовитыми грибами, хотим пропустить как можно меньше опасных случаев. Выбираем модель по полноте класса 1. Затем отдельно настраиваем порог по стоимости ошибок. AP в конце показывает, насколько хорошо ранжируются заявки.

```python
def scores_p(actual, predicted):
    """Метрики именно для опасного класса. Здесь это 1, для строк укажите свою метку."""
    # labels фиксирует порядок даже при отсутствии положительных прогнозов.
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        # Из всех реальных нарушений считаем долю найденных.
        "Recall p": recall_score(actual, predicted, zero_division=0),
        # Из всех тревог считаем долю подтверждённых. При отсутствии тревог возвращаем ноль.
        "Precision p": precision_score(actual, predicted, zero_division=0),
        # Объединяем precision и recall гармоническим средним для класса 1.
        "F1 p": f1_score(actual, predicted, zero_division=0),
        "FN": fn,
        "FP": fp,
        # По условию пропуск обходится в десять раз дороже ложной тревоги.
        "Стоимость": 10 * fn + fp,
    }


# Базовая модель всегда отвечает наиболее частым классом.
dummy = DummyClassifier(strategy="most_frequent")
# Частоты классов определяем по обучающим меткам.
dummy.fit(X_train, y_train)
print("Accuracy константы на train:", dummy.score(X_train, y_train))
display(pd.Series(scores_p(y_train, dummy.predict(X_train)), name="База").to_frame())
```

```text
Accuracy константы на train: 0.9044444444444445
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>База</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Recall p</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>Precision p</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>F1 p</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>FN</th>
      <td>86.0</td>
    </tr>
    <tr>
      <th>FP</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>Стоимость</th>
      <td>860.0</td>
    </tr>
  </tbody>
</table>

### Вывод
Константа правильно отвечает примерно в девяти случаях из десяти, но пропускает все нарушения. При ограниченном бюджете проверок сравниваем качество ранжирования по Average Precision (AP). После выбора модели ищем порог по стоимости. Если задание требует минимальной полноты, сначала оставьте допустимые пороги и среди них выберите наибольшую precision.

<a name="s2"></a>


## 2. Сравнение моделей на одинаковых фолдах

### Подготовим два набора полей
В исходном наборе восемь чисел. В расширенном добавим произведение двух первых столбцов. Так проверим, даёт ли что-то их совместное использование. В каждом опыте оставляем одни и те же пять частей данных.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

LR_NAME = "Логистическая регрессия"
RF_NAME = "Случайный лес"
XGB_NAME = "Градиентный бустинг"
METRIC_NAMES = ["Recall p", "F1 p", "Precision p"]
N_TRIALS = 8

def add_features(data):
    """Вычисляем дополнительное поле внутри каждой строки, без использования ответа."""
    return data.assign(product=data["x0"] * data["x1"])

X_train_raw = add_features(X_train)
X_test_raw = add_features(X_test)
y_train_enc, y_test_enc = y_train, y_test
NUMERIC_VARIANTS = {"Исходный": list(X_train), "Расширенный": list(X_train_raw)}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
splits = list(cv.split(X_train_raw, y_train_enc))

START_PARAMS = {
    LR_NAME: {"C": 1.0, "class_weight": None},
    RF_NAME: {"n_estimators": 96, "max_depth": None, "min_samples_leaf": 1,
              "max_features": "sqrt", "class_weight": None},
    XGB_NAME: {"n_estimators": 96, "max_depth": 6, "learning_rate": 0.16,
               "min_child_weight": 1, "scale_pos_weight": 1.0},
}


def make_classifier(name, params):
    """На каждом фолде начинаем с новой модели."""
    if name == LR_NAME:
        return LogisticRegression(max_iter=4000, random_state=SEED, **params)
    if name == RF_NAME:
        return RandomForestClassifier(random_state=SEED, n_jobs=2, **params)
    if name == XGB_NAME:
        return XGBClassifier(random_state=SEED, n_jobs=2, tree_method="hist", max_bin=64, **params)
    raise ValueError(name)
```

### Подготовка данных для каждого фолда
В одном фолде у нас четыре объекта. В **A** лежат вопросы для обучения, в **y_tr** — ответы к ним. В **B** лежат вопросы для проверки, в **y_va** — правильные ответы, с которыми сравним прогноз. Один раз готовим эти четвёрки и используем их повторно, когда меняем настройки модели.

```python
from time import perf_counter
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, precision_score, f1_score

def make_base_preprocessing():
    """Заполняем пустоты медианами и сохраняем названия столбцов."""
    return SimpleImputer(strategy="median").set_output(transform="pandas")


def make_variant_preprocessing(variant, scaler):
    """Выбираем столбцы и способ изменения масштаба."""
    from sklearn.compose import ColumnTransformer

    # Во время обучения и прогноза берём одни и те же столбцы в одном порядке.
    columns = NUMERIC_VARIANTS[variant]
    transform = StandardScaler() if scaler == "StandardScaler" else "passthrough"
    return ColumnTransformer(
        [("num", transform, columns)], verbose_feature_names_out=False
    ).set_output(transform="pandas")


fold_features = []
for train_idx, valid_idx in splits:
    # В каждом проходе заново вычисляем медианы только по учебным строкам.
    base = make_base_preprocessing()
    A = base.fit_transform(X_train_raw.iloc[train_idx])
    B = base.transform(X_train_raw.iloc[valid_idx])
    y_tr = y_train_enc.iloc[train_idx]
    y_va = y_train_enc.iloc[valid_idx]
    assert A.index.equals(y_tr.index) and B.index.equals(y_va.index)
    fold_features.append((A, B, y_tr, y_va))


def prepare_variant_folds(variant, scaler):
    """Готовим выбранный набор полей для всех проверок."""
    prepared = []
    for A, B, y_tr, y_va in fold_features:
        preprocessing = make_variant_preprocessing(variant, scaler)
        # На A запоминаем среднее и разброс. К B применяем уже найденные числа.
        A_scaled = preprocessing.fit_transform(A)
        B_scaled = preprocessing.transform(B)
        prepared.append((A_scaled, B_scaled, y_tr, y_va))
    return prepared


# Смотрим на первый фолд. Число вопросов должно совпасть с числом ответов.
A, B, y_tr, y_va = fold_features[0]
print("Учимся:", A.shape, y_tr.shape, "Проверяем:", B.shape, y_va.shape)
display(A.head(2))
```

```text
Учимся: (720, 9) (720,) Проверяем: (180, 9) (180,)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>x0</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
      <th>x4</th>
      <th>x5</th>
      <th>x6</th>
      <th>x7</th>
      <th>product</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>644</th>
      <td>0.056137</td>
      <td>-0.962196</td>
      <td>1.044709</td>
      <td>-1.031631</td>
      <td>-0.583738</td>
      <td>0.383604</td>
      <td>0.587226</td>
      <td>1.123039</td>
      <td>-0.054015</td>
    </tr>
    <tr>
      <th>758</th>
      <td>1.744822</td>
      <td>1.080621</td>
      <td>0.638542</td>
      <td>-0.602273</td>
      <td>1.454304</td>
      <td>2.211292</td>
      <td>-2.785419</td>
      <td>-2.832318</td>
      <td>1.885490</td>
    </tr>
  </tbody>
</table>

### Обучение и сравнение
Вызов `score_folds(lambda: make_classifier(name, params), folds)` читаем так. На каждом проходе создаём новую модель с теми же настройками, учим её на A и предсказываем ответы для B. Функция `lambda` позволяет создавать модель заново внутри цикла.

```python
def score_folds(model_factory, folds):
    """Получаем по одной строке результатов на каждую проверку."""
    scores = []
    for fold, (A, B, y_tr, y_va) in enumerate(folds, start=1):
        started = perf_counter()
        model = model_factory()
        model.fit(A, y_tr)
        elapsed = perf_counter() - started

        # В predict передаём только вопросы. Ответы используем после прогноза.
        predicted = model.predict(B)
        scores.append({"Фолд": fold, **scores_p(y_va, predicted), "Fit, с": elapsed})
    return pd.DataFrame(scores).set_index("Фолд")


def summarize_folds(scores):
    """Для каждой метрики показываем среднее и разброс между проверками."""
    summary = {}
    for metric in METRIC_NAMES:
        summary[metric] = scores[metric].mean()
        summary["σ " + metric] = scores[metric].std(ddof=0)
    return summary


SCALING_MODELS = {
    LR_NAME: lambda: LogisticRegression(max_iter=4000, random_state=SEED),
    RF_NAME: lambda: RandomForestClassifier(n_estimators=64, random_state=SEED, n_jobs=2),
}
scaling_rows = []


def compare_scaler(variant, scaler):
    """Сравниваем две модели на одном и том же варианте таблицы."""
    prepared = prepare_variant_folds(variant, scaler)
    for name, factory in SCALING_MODELS.items():
        scores = score_folds(factory, prepared)
        scaling_rows.append({"Набор": variant, "Скалирование": scaler,
                             "Модель": name, **summarize_folds(scores)})


for variant in NUMERIC_VARIANTS:
    compare_scaler(variant, "StandardScaler")
    compare_scaler(variant, "Без изменения")
display(pd.DataFrame(scaling_rows).round(4))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Набор</th>
      <th>Скалирование</th>
      <th>Модель</th>
      <th>Recall p</th>
      <th>σ Recall p</th>
      <th>F1 p</th>
      <th>σ F1 p</th>
      <th>Precision p</th>
      <th>σ Precision p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Исходный</td>
      <td>StandardScaler</td>
      <td>Логистическая регрессия</td>
      <td>0.4059</td>
      <td>0.0991</td>
      <td>0.5410</td>
      <td>0.1118</td>
      <td>0.8213</td>
      <td>0.1122</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Исходный</td>
      <td>StandardScaler</td>
      <td>Случайный лес</td>
      <td>0.6516</td>
      <td>0.1157</td>
      <td>0.7124</td>
      <td>0.0967</td>
      <td>0.8136</td>
      <td>0.1340</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Исходный</td>
      <td>Без изменения</td>
      <td>Логистическая регрессия</td>
      <td>0.4059</td>
      <td>0.0991</td>
      <td>0.5410</td>
      <td>0.1118</td>
      <td>0.8213</td>
      <td>0.1122</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Исходный</td>
      <td>Без изменения</td>
      <td>Случайный лес</td>
      <td>0.6516</td>
      <td>0.1157</td>
      <td>0.7124</td>
      <td>0.0967</td>
      <td>0.8136</td>
      <td>0.1340</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Расширенный</td>
      <td>StandardScaler</td>
      <td>Логистическая регрессия</td>
      <td>0.4405</td>
      <td>0.0685</td>
      <td>0.5854</td>
      <td>0.0687</td>
      <td>0.8906</td>
      <td>0.0950</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Расширенный</td>
      <td>StandardScaler</td>
      <td>Случайный лес</td>
      <td>0.6974</td>
      <td>0.1205</td>
      <td>0.7353</td>
      <td>0.1072</td>
      <td>0.7996</td>
      <td>0.1325</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Расширенный</td>
      <td>Без изменения</td>
      <td>Логистическая регрессия</td>
      <td>0.4641</td>
      <td>0.0646</td>
      <td>0.6073</td>
      <td>0.0621</td>
      <td>0.8978</td>
      <td>0.0896</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Расширенный</td>
      <td>Без изменения</td>
      <td>Случайный лес</td>
      <td>0.6974</td>
      <td>0.1205</td>
      <td>0.7353</td>
      <td>0.1072</td>
      <td>0.7996</td>
      <td>0.1325</td>
    </tr>
  </tbody>
</table>

<a name="s3"></a>


## 3. Подбор настроек через Optuna
Сначала проверяем заранее выбранные параметры. Для каждой следующей попытки берём тот же набор строк. Сравнение будет честным, потому что между попытками меняются только параметры. В таблице каждая строка — одна попытка, а столбец σ показывает, насколько различались оценки на отдельных частях.

```python
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Фиксируем одну шкалу для каждого набора до сравнения настроек.
model_folds = {variant: prepare_variant_folds(variant, "StandardScaler")
               for variant in NUMERIC_VARIANTS}


def suggest_parameters(name, trial):
    """Выбираем только те параметры, которые понимает текущий алгоритм."""
    if name == LR_NAME:
        # Большой C позволяет модели сильнее подстраиваться под учебные ответы.
        trial.suggest_float("C", 0.01, 30, log=True)
    elif name == RF_NAME:
        # Меняем количество деревьев и ограничиваем размер листьев.
        trial.suggest_int("n_estimators", 64, 128, step=32)
        trial.suggest_categorical("max_depth", [None, 16, 24, 32])
        trial.suggest_categorical("max_features", ["sqrt", 0.15])
        trial.suggest_int("min_samples_leaf", 1, 3)
    elif name == XGB_NAME:
        trial.suggest_int("n_estimators", 64, 160, step=32)
        trial.suggest_int("max_depth", 4, 8)
        trial.suggest_float("learning_rate", 0.06, 0.25, log=True)
        trial.suggest_categorical("min_child_weight", [1, 3, 5])
        # Вес ошибок по редкому классу в бустинге задаётся отдельно.
        trial.suggest_categorical("scale_pos_weight", [0.8, 1.0, 1.2])
    if name != XGB_NAME:
        trial.suggest_categorical("class_weight", [None, "balanced"])
    return trial.params


def tune_pair(name, variant):
    """Подбираем параметры одной модели на одном наборе признаков."""
    folds = model_folds[variant]

    def objective(trial):
        # Одна попытка задаёт параметры, затем мы проверяем их на всех фолдах.
        params = suggest_parameters(name, trial)
        scores = score_folds(lambda: make_classifier(name, params), folds)
        summary = summarize_folds(scores)
        # Сохраняем отдельные проверки, чтобы можно было разобрать плохой результат.
        trial.set_user_attr("fold_metrics", scores.reset_index().to_dict("records"))
        trial.set_user_attr("summary", summary)
        return summary[METRIC_NAMES[0]]

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(START_PARAMS[name])
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1)
    return study
```

```python
studies = {}
rows = []
for name in START_PARAMS:
    for variant in NUMERIC_VARIANTS:
        study = tune_pair(name, variant)
        studies[name, variant] = study
        for trial in study.trials:
            # В итоговой таблице сохраняем и оценки, и настройки для повторного обучения.
            rows.append({"Модель": name, "Набор": variant, "Проба": trial.number,
                         "Параметры": trial.params, **trial.user_attrs["summary"]})

cv_results = pd.DataFrame(rows)
# Показываем лучший результат каждой пары отдельно, чтобы видеть все модели.
indices = cv_results.groupby(["Модель", "Набор"])[METRIC_NAMES[0]].idxmax()
display(cv_results.loc[indices].drop(columns="Параметры").round(4))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Модель</th>
      <th>Набор</th>
      <th>Проба</th>
      <th>Recall p</th>
      <th>σ Recall p</th>
      <th>F1 p</th>
      <th>σ F1 p</th>
      <th>Precision p</th>
      <th>σ Precision p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>33</th>
      <td>Градиентный бустинг</td>
      <td>Исходный</td>
      <td>1</td>
      <td>0.6621</td>
      <td>0.1029</td>
      <td>0.7410</td>
      <td>0.0817</td>
      <td>0.8474</td>
      <td>0.0502</td>
    </tr>
    <tr>
      <th>40</th>
      <td>Градиентный бустинг</td>
      <td>Расширенный</td>
      <td>0</td>
      <td>0.6627</td>
      <td>0.0684</td>
      <td>0.7347</td>
      <td>0.0653</td>
      <td>0.8267</td>
      <td>0.0703</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Логистическая регрессия</td>
      <td>Исходный</td>
      <td>4</td>
      <td>0.7902</td>
      <td>0.0717</td>
      <td>0.4120</td>
      <td>0.0402</td>
      <td>0.2792</td>
      <td>0.0302</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Логистическая регрессия</td>
      <td>Расширенный</td>
      <td>4</td>
      <td>0.8131</td>
      <td>0.0700</td>
      <td>0.4187</td>
      <td>0.0423</td>
      <td>0.2823</td>
      <td>0.0313</td>
    </tr>
    <tr>
      <th>17</th>
      <td>Случайный лес</td>
      <td>Исходный</td>
      <td>1</td>
      <td>0.7320</td>
      <td>0.1162</td>
      <td>0.7404</td>
      <td>0.1113</td>
      <td>0.7573</td>
      <td>0.1248</td>
    </tr>
    <tr>
      <th>30</th>
      <td>Случайный лес</td>
      <td>Расширенный</td>
      <td>6</td>
      <td>0.7549</td>
      <td>0.1373</td>
      <td>0.7505</td>
      <td>0.1254</td>
      <td>0.7592</td>
      <td>0.1364</td>
    </tr>
  </tbody>
</table>

### Выбор и повторное обучение
Теперь берём лучшую конфигурацию и учим её на всех учебных строках. В `final_pipeline` сохраняем три шага. Сначала заполняем пропуски, потом выбираем столбцы и меняем масштаб, затем получаем прогноз. В приложение передаём все три шага вместе.

```python
# При почти одинаковой полноте предпочтём более высокий F1.
close_recall = cv_results["Recall p"].max() - 0.0005
shortlist = cv_results.loc[cv_results["Recall p"] >= close_recall].sort_values(
    ["F1 p", "Precision p", "σ Recall p"],
    ascending=[False, False, True], kind="stable"
)
winner = shortlist.iloc[0]
winner_name, winner_variant = winner[["Модель", "Набор"]]


def make_final_pipeline(row):
    """Восстанавливаем все шаги по одной строке таблицы результатов."""
    return Pipeline([
        ("base", make_base_preprocessing()),
        ("variant", make_variant_preprocessing(row["Набор"], "StandardScaler")),
        ("model", make_classifier(row["Модель"], row["Параметры"])),
    ])


final_pipeline = make_final_pipeline(winner)
final_pipeline.fit(X_train_raw, y_train_enc)
# Срез до последнего шага показывает таблицу, которую получает классификатор.
prepared_train = final_pipeline[:-1].transform(X_train_raw)
print(winner_name, winner_variant, winner["Параметры"])
display(prepared_train.head(2))
```

```text
Логистическая регрессия Расширенный {'C': 20.0331127526601, 'class_weight': 'balanced'}
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>x0</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
      <th>x4</th>
      <th>x5</th>
      <th>x6</th>
      <th>x7</th>
      <th>product</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>644</th>
      <td>-0.881262</td>
      <td>-1.156007</td>
      <td>0.518889</td>
      <td>-0.052016</td>
      <td>-0.976311</td>
      <td>0.226805</td>
      <td>0.480309</td>
      <td>1.100784</td>
      <td>-0.513382</td>
    </tr>
    <tr>
      <th>758</th>
      <td>0.744027</td>
      <td>0.033074</td>
      <td>0.282962</td>
      <td>0.387351</td>
      <td>1.310327</td>
      <td>1.350890</td>
      <td>-1.137592</td>
      <td>-2.680218</td>
      <td>0.187521</td>
    </tr>
  </tbody>
</table>

```python
# Проверяем порядок строк и признаков перед расчётом итоговых метрик.
prepared_test = final_pipeline[:-1].transform(X_test_raw)
assert prepared_test.columns.equals(prepared_train.columns)
assert prepared_test.index.equals(y_test_enc.index)
final_model = final_pipeline.named_steps["model"]
positive_idx = final_model.classes_.tolist().index(1)
train_pred = final_model.predict(prepared_train)
test_pred = final_model.predict(prepared_test)
test_prob_p = final_model.predict_proba(prepared_test)[:, positive_idx]

evaluation = pd.DataFrame({
    "Train": scores_p(y_train_enc, train_pred),
    "CV": winner[METRIC_NAMES].to_dict(),
    "Test": scores_p(y_test_enc, test_pred),
    "Dummy": scores_p(y_test_enc, dummy.predict(X_test)),
}).T
display(evaluation[METRIC_NAMES].round(4))

# Дальше подбираем порог по прогнозам на учебных фолдах.
best = final_pipeline
X_train, X_test = X_train_raw, X_test_raw
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Recall p</th>
      <th>F1 p</th>
      <th>Precision p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Train</th>
      <td>0.8140</td>
      <td>0.4167</td>
      <td>0.2800</td>
    </tr>
    <tr>
      <th>CV</th>
      <td>0.8131</td>
      <td>0.4187</td>
      <td>0.2823</td>
    </tr>
    <tr>
      <th>Test</th>
      <td>0.7931</td>
      <td>0.3898</td>
      <td>0.2584</td>
    </tr>
    <tr>
      <th>Dummy</th>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
  </tbody>
</table>

<a name="s4"></a>


## 4. Порог, стоимость и калибровка

Вероятность 0,08 означает, что при обычном пороге 0,5 проверку не назначат. При пороге 0,04 заявку отправят на проверку. Считаем, сколько будет стоить каждое такое правило, и выбираем самое дешёвое до обращения к тесту.

```python
# Каждую строку оценивает модель, обученная на остальных фолдах.
oof = cross_val_predict(best, X_train, y_train, cv=splits, method="predict_proba")[:, 1]
# На сетке из 101 порога найдём компромисс между пропуском и ложной тревогой.
costs = pd.DataFrame(
    # Сравниваем вероятности с каждым порогом и записываем ошибки в отдельную строку.
    [{"Порог": t, **scores_p(y_train, oof >= t)} for t in np.linspace(0, 1, 101)]
)
# idxmin находит строку с наименьшими затратами. loc берёт из этой строки число в столбце «Порог».
threshold = costs.loc[costs["Стоимость"].idxmin(), "Порог"]
display(costs.loc[costs["Порог"].isin([threshold, 0.5])])
# Теперь один раз обучаем победителя на всех доступных обучающих строках.
best.fit(X_train, y_train)
# Извлекаем вероятность класса 1 для отложенных объектов.
prob = best.predict_proba(X_test)[:, 1]
# Применяем выбранную границу и превращаем True и False в 1 и 0.
pred = (prob >= threshold).astype(int)
display(pd.Series(scores_p(y_test, pred), name="Тест").to_frame())
print("ROC-AUC", roc_auc_score(y_test, prob), "AP", average_precision_score(y_test, prob))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Порог</th>
      <th>Recall p</th>
      <th>Precision p</th>
      <th>F1 p</th>
      <th>FN</th>
      <th>FP</th>
      <th>Стоимость</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>50</th>
      <td>0.50</td>
      <td>0.813953</td>
      <td>0.281124</td>
      <td>0.417910</td>
      <td>16</td>
      <td>179</td>
      <td>339</td>
    </tr>
    <tr>
      <th>65</th>
      <td>0.65</td>
      <td>0.709302</td>
      <td>0.476562</td>
      <td>0.570093</td>
      <td>25</td>
      <td>67</td>
      <td>317</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Тест</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Recall p</th>
      <td>0.586207</td>
    </tr>
    <tr>
      <th>Precision p</th>
      <td>0.320755</td>
    </tr>
    <tr>
      <th>F1 p</th>
      <td>0.414634</td>
    </tr>
    <tr>
      <th>FN</th>
      <td>12.000000</td>
    </tr>
    <tr>
      <th>FP</th>
      <td>36.000000</td>
    </tr>
    <tr>
      <th>Стоимость</th>
      <td>156.000000</td>
    </tr>
  </tbody>
</table>

```text
ROC-AUC 0.8367476778216059 AP 0.566658138305784
```

Сравним строки для порога 0,5 и найденного порога. Снижение порога обычно уменьшает FN и увеличивает FP. Выбираем правило по стоимости на обучающих строках. Итоговые расходы считаем на тесте отдельно.

Если ста заявкам модель дала риск около 20%, примерно в двадцати из них ожидаем нарушение. График помогает проверить это соответствие. Точки ниже диагонали означают, что реальных нарушений меньше, чем ожидала модель.

```python
from sklearn.calibration import CalibrationDisplay

# Диагональ означает совпадение вероятности с фактической долей событий в группе.
CalibrationDisplay.from_predictions(
    # Разбиваем прогнозы на пять групп примерно одинаковой численности.
    y_test, prob, n_bins=5, strategy="quantile", name=winner_name
)
plt.show()
print("Brier", brier_score_loss(y_test, prob))
# Разбираем наиболее уверенные пропуски. Присваивание массива идёт по порядку X_test.
errors = X_test.assign(actual=y_test, probability=prob, predicted=pred)
# Отбираем пропущенные нарушения с самыми низкими оценками риска.
display(errors.query("actual == 1 and predicted == 0").nsmallest(4, "probability"))
```

![Результат 1](img/07_Models-1.png)

```text
Brier 0.16081989517585332
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>x0</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
      <th>x4</th>
      <th>x5</th>
      <th>x6</th>
      <th>x7</th>
      <th>product</th>
      <th>actual</th>
      <th>probability</th>
      <th>predicted</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1000</th>
      <td>1.770263</td>
      <td>4.459142</td>
      <td>1.263775</td>
      <td>-2.687817</td>
      <td>0.947360</td>
      <td>1.247143</td>
      <td>-3.122998</td>
      <td>0.358207</td>
      <td>7.893855</td>
      <td>1</td>
      <td>0.052307</td>
      <td>0</td>
    </tr>
    <tr>
      <th>461</th>
      <td>0.309070</td>
      <td>2.475522</td>
      <td>-0.337010</td>
      <td>-3.099009</td>
      <td>-0.422618</td>
      <td>0.158207</td>
      <td>0.617225</td>
      <td>-2.005576</td>
      <td>0.765109</td>
      <td>1</td>
      <td>0.117918</td>
      <td>0</td>
    </tr>
    <tr>
      <th>833</th>
      <td>0.079184</td>
      <td>2.502819</td>
      <td>2.358449</td>
      <td>-2.357062</td>
      <td>-1.259214</td>
      <td>-1.713039</td>
      <td>0.054371</td>
      <td>0.652842</td>
      <td>0.198183</td>
      <td>1</td>
      <td>0.341593</td>
      <td>0</td>
    </tr>
    <tr>
      <th>880</th>
      <td>0.509292</td>
      <td>1.316639</td>
      <td>0.582786</td>
      <td>-1.381561</td>
      <td>0.036081</td>
      <td>0.415463</td>
      <td>-0.617886</td>
      <td>0.687067</td>
      <td>0.670553</td>
      <td>1</td>
      <td>0.373500</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

### Интерпретация
Brier — средняя квадратичная ошибка вероятности, меньше лучше. Если при заявленных 0,8 событие встречается лишь в половине случаев, модель переоценивает риск. Для коррекции сравните CalibratedClassifierCV с method="sigmoid" и "isotonic" внутри обучения. Для изотонической калибровки нужно больше наблюдений. После коррекции порог выбирают заново. Поиск параметров уже использовал обучающие фолды, поэтому OOF-стоимость служит для настройки, итог даёт отложенная часть.

<a name="s5"></a>


## 5. Gain, Lift и ограничение на число проверок

Допустим, из 100 заявок 10 содержат нарушение. Проверили первые 20 и нашли 6. Точность списка равна 6/20 = 30%, нашли 6/10 = 60% всех нарушений. Доля нарушений в списке втрое выше общей, поэтому Lift равен 3.

```python
def top_metrics(actual, probability, k):
    """Оценивает первые k мест после сортировки по убыванию риска."""
    # Проверяем размер списка и исключаем деление на ноль при отсутствии событий.
    if not 1 <= k <= len(actual) or np.sum(actual) == 0:
        raise ValueError("Проверьте размер списка и наличие событий")
    # Индексы после сортировки позиционные. Приводим Series к массиву перед выбором.
    idx = np.argsort(-np.asarray(probability), kind="stable")[:k]
    # Складываем бинарные ответы выбранных заявок, получая число найденных нарушений.
    hits = np.asarray(actual)[idx].sum()
    return {
        "K": k,
        # Считаем долю подтверждённых нарушений в выбранном списке.
        "Precision@K": hits / k,
        # Делим число найденных нарушений на их общее количество.
        "Gain": hits / np.sum(actual),
        # Сравниваем точность списка с частотой нарушений во всей выборке.
        "Lift": (hits / k) / np.mean(actual),
    }


display(pd.DataFrame([top_metrics(y_test, prob, k) for k in [10, 30, 60, len(y_test)]]))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>K</th>
      <th>Precision@K</th>
      <th>Gain</th>
      <th>Lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>10</td>
      <td>1.000000</td>
      <td>0.344828</td>
      <td>10.344828</td>
    </tr>
    <tr>
      <th>1</th>
      <td>30</td>
      <td>0.466667</td>
      <td>0.482759</td>
      <td>4.827586</td>
    </tr>
    <tr>
      <th>2</th>
      <td>60</td>
      <td>0.300000</td>
      <td>0.620690</td>
      <td>3.103448</td>
    </tr>
    <tr>
      <th>3</th>
      <td>300</td>
      <td>0.096667</td>
      <td>1.000000</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>

Gain показывает долю всех нарушений в выбранном списке. Lift равен отношению точности списка к общей частоте нарушений. При выборе всех строк обе величины равны 1. Если проверяющий успевает обработать только 30 заявок, показателен ряд K=30. Для выдачи отдельно по пользователям дополнительно посчитайте метрики на каждый запрос и затем усредните.
