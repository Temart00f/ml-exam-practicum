[← Все темы](../README.md) · [Ноутбук](../10_Warcraft.ipynb)

# От первой строки до прогноза · Warcraft
Открываем рядом [warcraft.ipynb из Pracs5](https://github.com/terracodum/Pracs5/blob/9561d122377bd9016f3e4a91b06ff53500e1ceb7/warcraft.md). Берём тот же [CSV с разделителем ;](https://raw.githubusercontent.com/terracodum/Pracs5/9561d122377bd9016f3e4a91b06ff53500e1ceb7/warcraft_semicolon.csv). Весь путь ниже читаем сверху вниз. Все результаты уже на странице.

[1. Данные](#data) · [2. Пропуски](#missing) · [3. Признаки](#features) · [4. Фолды](#folds) · [5. Подбор](#search) · [6. Ошибки](#test) · [7. Перенос на экзамен](#transfer)

**Что повторяем.** В строке описан один гриб. По его признакам предсказываем класс из таблицы. В примере разбираем учебную разметку. Для решения о безопасности реальных грибов такая модель непригодна.

**Что сократили.** Берём 5 000 строк из train, по две пробы на каждую пару «модель и набор». Это 3 × 3 × 2 × 5 = 90 обучений при подборе. Для полного учебного объёма задаём TRAIN_LIMIT = None и N_TRIALS = 8. Метрики сокращённого опыта сравниваем только внутри этого ноутбука.

<a name="data"></a>

## 1. Читаем таблицу и отделяем ответы
Для локального запуска кладём файл рядом с ноутбуком. Если открыли таблицу и вместо 21 столбца видим один длинный текст, проверяем символ-разделитель.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
from sklearn.dummy import DummyClassifier

SEED = 42
TRAIN_LIMIT = 5000
N_TRIALS = 2

df = pd.read_csv("warcraft_semicolon.csv", sep=";")
print("Строк и столбцов:", df.shape)
print("Полных повторов:", df.duplicated().sum())
# Смотрим на несколько полей одной записи, чтобы увидеть исходные значения.
display(df[["cap-diameter", "stem-height", "stem-width", "stem-root", "class"]].head())
display(df.isna().sum().sort_values(ascending=False).head(8))
```

```text
Строк и столбцов: (61069, 21)
Полных повторов: 96
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>cap-diameter</th>
      <th>stem-height</th>
      <th>stem-width</th>
      <th>stem-root</th>
      <th>class</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>15.26</td>
      <td>16.95</td>
      <td>17.09</td>
      <td>s</td>
      <td>p</td>
    </tr>
    <tr>
      <th>1</th>
      <td>16.60</td>
      <td>17.99</td>
      <td>18.19</td>
      <td>s</td>
      <td>p</td>
    </tr>
    <tr>
      <th>2</th>
      <td>14.07</td>
      <td>17.80</td>
      <td>17.74</td>
      <td>s</td>
      <td>p</td>
    </tr>
    <tr>
      <th>3</th>
      <td>14.17</td>
      <td>NaN</td>
      <td>15.98</td>
      <td>s</td>
      <td>p</td>
    </tr>
    <tr>
      <th>4</th>
      <td>14.64</td>
      <td>16.53</td>
      <td>17.20</td>
      <td>s</td>
      <td>p</td>
    </tr>
  </tbody>
</table>

```text
veil-type            57892
spore-print-color    54715
veil-color           53656
stem-root            51538
stem-surface         38124
gill-spacing         25063
cap-surface          14120
gill-attachment       9884
dtype: int64
```

```python
# Сначала убираем одинаковые строки. Иначе копия проверочного гриба может попасть в обучение.
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="class")
y = df["class"]
assert set(y) == {"e", "p"}

# Сначала делим весь набор так же, как в Pracs5. Проверочные строки не сокращаем.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
print("До сокращения:", X_train.shape, X_test.shape)
if TRAIN_LIMIT is not None and TRAIN_LIMIT < len(X_train):
    # Берём часть обучающих грибов с тем же соотношением классов.
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train, train_size=TRAIN_LIMIT, stratify=y_train, random_state=SEED
    )

# Сохраняем исходные строки. В конце именно их подадим всей цепочке.
X_train_raw, X_test_raw = X_train.copy(), X_test.copy()
y_train_enc = y_train.eq("p").astype(int)
y_test_enc = y_test.eq("p").astype(int)
display(pd.DataFrame({"Буква": y_train, "Ответ модели": y_train_enc}).head())
print("Учебных строк:", len(X_train_raw), "проверочных:", len(X_test_raw))
```

```text
До сокращения: (48778, 20) (12195, 20)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Буква</th>
      <th>Ответ модели</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>49233</th>
      <td>e</td>
      <td>0</td>
    </tr>
    <tr>
      <th>38812</th>
      <td>p</td>
      <td>1</td>
    </tr>
    <tr>
      <th>35961</th>
      <td>p</td>
      <td>1</td>
    </tr>
    <tr>
      <th>36031</th>
      <td>e</td>
      <td>0</td>
    </tr>
    <tr>
      <th>26443</th>
      <td>e</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

```text
Учебных строк: 5000 проверочных: 12195
```

<a name="missing"></a>

## 2. Разбираемся, почему поле пустое
Если у гриба нет ножки, пустая высота означает одно. Если ножку просто забыли измерить — другое. В первом случае ставим ноль, во втором оцениваем высоту по похожим грибам. Условие stem-root = f берём из учебного разбора. Пустое поле stem-root само по себе этого не доказывает.

```python
num_features = ["cap-diameter", "stem-height", "stem-width"]
stem_size_cols = ["stem-height", "stem-width"]
cat_features = [col for col in X_train if col not in num_features]


def fill_stemless_sizes(data):
    """Заполняем только пропуски у грибов, отмеченных как грибы без ножки."""
    no_stem = data["stem-root"].eq("f")
    # loc выбирает нужные строки и два столбца. Известные значения сохраняем.
    data.loc[no_stem, stem_size_cols] = data.loc[no_stem, stem_size_cols].fillna(0)
    return data


def mark_unspecified_ring(data):
    """Отличаем отсутствие кольца от случая, когда кольцо есть, а тип не указан."""
    mask = data["has-ring"].eq("t") & data["ring-type"].eq("f")
    data.loc[mask, "ring-type"] = "unspecified"
    return int(mask.sum())


def apply_row_rules(data):
    # Копируем таблицу, потому что обе функции меняют её ячейки.
    result = fill_stemless_sizes(data.copy())
    mark_unspecified_ring(result)
    return result


train_rules = apply_row_rules(X_train_raw)
display(pd.DataFrame({"Было пусто": X_train_raw.isna().sum(),
                      "Осталось пусто": train_rules.isna().sum()}).loc[stem_size_cols])
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Было пусто</th>
      <th>Осталось пусто</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>stem-height</th>
      <td>725</td>
      <td>719</td>
    </tr>
    <tr>
      <th>stem-width</th>
      <td>546</td>
      <td>539</td>
    </tr>
  </tbody>
</table>

### Зачем одна функция возвращает другую
Выполняем `fill = fit_imputer("медиана", train_rules)`. Получаем функцию, которая запомнила две медианы. Теперь `fill(новые_строки)` применяет их к новым грибам. Для KNN запоминаем известные измерения, чтобы потом найти соседей.

```python
from sklearn.impute import KNNImputer

KNN_K = 20

def fit_imputer(method, data, k=KNN_K):
    """По учебным строкам готовим способ заполнения высоты и ширины ножки."""
    known = data.loc[data["stem-root"] != "f", num_features]
    if method in ("среднее", "медиана"):
        sizes = known[stem_size_cols]
        values = sizes.mean() if method == "среднее" else sizes.median()
        # Возвращаем две колонки. Остальные части таблицы здесь не меняем.
        return lambda part: part[stem_size_cols].fillna(values)

    if method != "KNNImputer":
        raise ValueError(method)
    # Приводим размеры к одной шкале, чтобы миллиметры не перевесили сантиметры.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(known)
    imputer = KNNImputer(n_neighbors=k).fit(scaled)

    def fill(part):
        # Ищем похожие строки только для грибов с пропусками.
        result = part[stem_size_cols].copy()
        missing = result.isna().any(axis=1)
        if missing.any():
            rows = part.loc[missing, num_features]
            restored = imputer.transform(scaler.transform(rows))
            # Возвращаем исходные единицы и отбрасываем первый столбец — диаметр шляпки.
            result.loc[missing] = scaler.inverse_transform(restored)[:, 1:]
        return result

    return fill


def fit_cat_filler(strategy, data):
    """Готовим замену пустых категорий по каждому столбцу."""
    if strategy == "unknown":
        values = dict.fromkeys(cat_features, "unknown")
    elif strategy == "мода":
        values = data[cat_features].mode().iloc[0].fillna("unknown").to_dict()
    else:
        raise ValueError(strategy)
    return lambda part: part.fillna(values)
```

```python
# Прячем известную высоту у части строк и проверяем три способа на одних грибах.
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

learn, check = train_test_split(train_rules, test_size=0.2, random_state=SEED)
check = check.loc[check["stem-root"] != "f"].dropna(subset=stem_size_cols)
hidden = check.copy()
hidden["stem-height"] = np.nan

for method in ["среднее", "медиана", "KNNImputer"]:
    fill = fit_imputer(method, learn)
    predicted = fill(hidden)["stem-height"]
    print(method, "MAE:", round(mean_absolute_error(check["stem-height"], predicted), 3))
```

```text
среднее MAE: 2.153
медиана MAE: 2.056
```

```text
KNNImputer MAE: 1.791
```

<a name="features"></a>

## 3. Добавляем пропорции и кодируем категории
Дальше повторяем вариант с 20 соседями и отдельной категорией unknown. Если ширина ножки 10 мм, а шляпка 5 см, отношение равно 1/5 = 0,2. Поэтому сначала переводим миллиметры в сантиметры.

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

RATIO_COLS = ["stem-height/cap", "stem-width/cap"]
LOG_COLS = ["log-cap", "log-stem-height", "log-stem-width"]
GENERATED_COLS = RATIO_COLS + LOG_COLS
NUMERIC_VARIANTS = {
    "Исходные": num_features,
    "Расширенные": num_features + GENERATED_COLS,
    "Компактные": ["log-cap", *RATIO_COLS],
}


def add_geometry(data):
    """Вычисляем пять новых столбцов, исходные размеры оставляем в прежних единицах."""
    sizes = data[num_features].copy()
    sizes["stem-width"] = sizes["stem-width"] / 10
    result = data.copy()
    # Нулевой диаметр заменяем пропуском перед делением, затем даём отношению код 0.
    cap = sizes["cap-diameter"].replace(0, np.nan)
    for col, ratio in zip(stem_size_cols, RATIO_COLS):
        result[ratio] = (sizes[col] / cap).fillna(0)
    # log1p вычисляет log(1 + x) и работает даже при нулевой высоте.
    result[LOG_COLS] = np.log1p(sizes.to_numpy())
    return result


class StemImputer(TransformerMixin, BaseEstimator):
    """Подключаем уже написанные функции к sklearn через методы fit и transform."""

    def fit(self, X, y=None):
        # В каждом фолде запоминаем только доступные для обучения примеры.
        self.fill_ = fit_imputer("KNNImputer", X, k=KNN_K)
        self.fill_categories_ = fit_cat_filler("unknown", X)
        return self

    def transform(self, X):
        result = X.copy()
        result[stem_size_cols] = self.fill_(result)
        return self.fill_categories_(result)


def make_encoder(name):
    if name != "One-Hot":
        raise ValueError(name)
    # Убираем первый уровень каждого поля. Новое значение даёт нули по всей группе.
    return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)


def make_base_preprocessing():
    """Повторяем четыре операции в одном порядке и на обучении, и на проверке."""
    encoding = ColumnTransformer([
        ("sizes", "passthrough", num_features + GENERATED_COLS),
        ("categories", make_encoder("One-Hot"), cat_features),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([
        ("row_rules", FunctionTransformer(apply_row_rules)),
        ("imputation", StemImputer()),
        ("geometry", FunctionTransformer(add_geometry)),
        ("encoding", encoding),
    ])


# Покажем одну строку на всех этапах. Для CV позже заново обучим каждую цепочку.
example_idx = train_rules.index[train_rules["stem-height"].isna()][0]
preview = make_base_preprocessing().fit(X_train_raw)
display(X_train_raw.loc[[example_idx], num_features])
display(preview.transform(X_train_raw.loc[[example_idx]])[num_features + RATIO_COLS])
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>cap-diameter</th>
      <th>stem-height</th>
      <th>stem-width</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>22495</th>
      <td>7.26</td>
      <td>NaN</td>
      <td>16.13</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>cap-diameter</th>
      <th>stem-height</th>
      <th>stem-width</th>
      <th>stem-height/cap</th>
      <th>stem-width/cap</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>22495</th>
      <td>7.26</td>
      <td>6.8395</td>
      <td>16.13</td>
      <td>0.94208</td>
      <td>0.222176</td>
    </tr>
  </tbody>
</table>

<a name="folds"></a>

## 4. Сравниваем наборы признаков
В каждом наборе сохраняем одинаковые признаки цвета, формы и других категорий. Меняем только числовые поля. Так можно проверить, помогает ли добавление пропорций. Для каждого фолда получаем собственные медианы или соседей и свой список известных категорий.

```python
from time import perf_counter

def encoded_categories(data):
    """Оставляем имена всех столбцов-индикаторов после One-Hot."""
    return [col for col in data if col not in num_features + GENERATED_COLS]


def make_variant_preprocessing(variant, scaler):
    # На каждом фолде количество известных цветов может меняться.
    # Поэтому передаём функцию выбора категорий, а не список с другого фолда.
    transform = StandardScaler() if scaler == "StandardScaler" else "passthrough"
    return ColumnTransformer([
        ("numbers", transform, NUMERIC_VARIANTS[variant]),
        ("flags", "passthrough", encoded_categories),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def scores_p(actual, predicted):
    # p обозначили единицей. Считаем, какую часть p нашли и как часто ошибались.
    return {
        "Recall p": recall_score(actual, predicted, pos_label=1, zero_division=0),
        "Precision p": precision_score(actual, predicted, pos_label=1, zero_division=0),
        "F1 p": f1_score(actual, predicted, pos_label=1, zero_division=0),
    }


dummy = DummyClassifier(strategy="most_frequent").fit(X_train_raw, y_train_enc)
print("Всегда выбираем:", dummy.classes_[dummy.class_prior_.argmax()])
print(scores_p(y_train_enc, dummy.predict(X_train_raw)))
```

```text
Всегда выбираем: 1
{'Recall p': 1.0, 'Precision p': 0.5542, 'F1 p': 0.7131643289151975}
```

### Почему одной полноты мало
Здесь класс p встречается чаще. Если назвать все грибы ядовитыми, найдём все p, но ошибёмся на каждом e. Поэтому рядом с Recall p смотрим Precision p и F1 p. В этой задаче это особенно важно при сравнении с Dummy.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

LR_NAME = "Логистическая регрессия"
RF_NAME = "Случайный лес"
XGB_NAME = "Градиентный бустинг"
METRIC_NAMES = ["Recall p", "F1 p", "Precision p"]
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
Учимся: (4000, 117) (4000,) Проверяем: (1000, 117) (1000,)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>cap-diameter</th>
      <th>stem-height</th>
      <th>stem-width</th>
      <th>stem-height/cap</th>
      <th>stem-width/cap</th>
      <th>log-cap</th>
      <th>log-stem-height</th>
      <th>log-stem-width</th>
      <th>cap-shape_c</th>
      <th>cap-shape_f</th>
      <th>...</th>
      <th>habitat_g</th>
      <th>habitat_h</th>
      <th>habitat_l</th>
      <th>habitat_m</th>
      <th>habitat_p</th>
      <th>habitat_u</th>
      <th>habitat_w</th>
      <th>season_s</th>
      <th>season_u</th>
      <th>season_w</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>38812</th>
      <td>7.00</td>
      <td>8.11</td>
      <td>17.39</td>
      <td>1.158571</td>
      <td>0.248429</td>
      <td>2.079442</td>
      <td>2.209373</td>
      <td>1.007593</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>36031</th>
      <td>5.78</td>
      <td>5.43</td>
      <td>6.28</td>
      <td>0.939446</td>
      <td>0.108651</td>
      <td>1.913977</td>
      <td>1.860975</td>
      <td>0.487352</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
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
      <td>Исходные</td>
      <td>StandardScaler</td>
      <td>Логистическая регрессия</td>
      <td>0.8549</td>
      <td>0.0107</td>
      <td>0.8616</td>
      <td>0.0060</td>
      <td>0.8688</td>
      <td>0.0149</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Исходные</td>
      <td>StandardScaler</td>
      <td>Случайный лес</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.9996</td>
      <td>0.0004</td>
      <td>0.9993</td>
      <td>0.0009</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Исходные</td>
      <td>Без изменения</td>
      <td>Логистическая регрессия</td>
      <td>0.8553</td>
      <td>0.0099</td>
      <td>0.8619</td>
      <td>0.0057</td>
      <td>0.8688</td>
      <td>0.0149</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Исходные</td>
      <td>Без изменения</td>
      <td>Случайный лес</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.9996</td>
      <td>0.0004</td>
      <td>0.9993</td>
      <td>0.0009</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Расширенные</td>
      <td>StandardScaler</td>
      <td>Логистическая регрессия</td>
      <td>0.8722</td>
      <td>0.0072</td>
      <td>0.8747</td>
      <td>0.0083</td>
      <td>0.8772</td>
      <td>0.0143</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Расширенные</td>
      <td>StandardScaler</td>
      <td>Случайный лес</td>
      <td>0.9996</td>
      <td>0.0007</td>
      <td>0.9978</td>
      <td>0.0009</td>
      <td>0.9961</td>
      <td>0.0024</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Расширенные</td>
      <td>Без изменения</td>
      <td>Логистическая регрессия</td>
      <td>0.8650</td>
      <td>0.0088</td>
      <td>0.8706</td>
      <td>0.0091</td>
      <td>0.8763</td>
      <td>0.0144</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Расширенные</td>
      <td>Без изменения</td>
      <td>Случайный лес</td>
      <td>0.9996</td>
      <td>0.0007</td>
      <td>0.9978</td>
      <td>0.0009</td>
      <td>0.9961</td>
      <td>0.0024</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Компактные</td>
      <td>StandardScaler</td>
      <td>Логистическая регрессия</td>
      <td>0.8593</td>
      <td>0.0131</td>
      <td>0.8658</td>
      <td>0.0069</td>
      <td>0.8727</td>
      <td>0.0122</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Компактные</td>
      <td>StandardScaler</td>
      <td>Случайный лес</td>
      <td>0.9996</td>
      <td>0.0007</td>
      <td>0.9991</td>
      <td>0.0011</td>
      <td>0.9986</td>
      <td>0.0018</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Компактные</td>
      <td>Без изменения</td>
      <td>Логистическая регрессия</td>
      <td>0.8585</td>
      <td>0.0140</td>
      <td>0.8649</td>
      <td>0.0066</td>
      <td>0.8717</td>
      <td>0.0129</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Компактные</td>
      <td>Без изменения</td>
      <td>Случайный лес</td>
      <td>0.9996</td>
      <td>0.0007</td>
      <td>0.9991</td>
      <td>0.0011</td>
      <td>0.9986</td>
      <td>0.0018</td>
    </tr>
  </tbody>
</table>

<a name="search"></a>


## 5. Подбор настроек через Optuna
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

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=min(4, N_TRIALS - 1))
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
      <th>13</th>
      <td>Градиентный бустинг</td>
      <td>Исходные</td>
      <td>1</td>
      <td>0.9960</td>
      <td>0.0027</td>
      <td>0.9958</td>
      <td>0.0014</td>
      <td>0.9957</td>
      <td>0.0009</td>
    </tr>
    <tr>
      <th>17</th>
      <td>Градиентный бустинг</td>
      <td>Компактные</td>
      <td>1</td>
      <td>0.9968</td>
      <td>0.0035</td>
      <td>0.9948</td>
      <td>0.0026</td>
      <td>0.9928</td>
      <td>0.0039</td>
    </tr>
    <tr>
      <th>15</th>
      <td>Градиентный бустинг</td>
      <td>Расширенные</td>
      <td>1</td>
      <td>0.9960</td>
      <td>0.0021</td>
      <td>0.9957</td>
      <td>0.0009</td>
      <td>0.9953</td>
      <td>0.0018</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Логистическая регрессия</td>
      <td>Исходные</td>
      <td>1</td>
      <td>0.8556</td>
      <td>0.0107</td>
      <td>0.8616</td>
      <td>0.0067</td>
      <td>0.8679</td>
      <td>0.0152</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Логистическая регрессия</td>
      <td>Компактные</td>
      <td>0</td>
      <td>0.8593</td>
      <td>0.0131</td>
      <td>0.8658</td>
      <td>0.0069</td>
      <td>0.8727</td>
      <td>0.0122</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Логистическая регрессия</td>
      <td>Расширенные</td>
      <td>0</td>
      <td>0.8722</td>
      <td>0.0072</td>
      <td>0.8747</td>
      <td>0.0083</td>
      <td>0.8772</td>
      <td>0.0143</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Случайный лес</td>
      <td>Исходные</td>
      <td>0</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.9996</td>
      <td>0.0004</td>
      <td>0.9993</td>
      <td>0.0009</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Случайный лес</td>
      <td>Компактные</td>
      <td>0</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.9993</td>
      <td>0.0009</td>
      <td>0.9986</td>
      <td>0.0018</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Случайный лес</td>
      <td>Расширенные</td>
      <td>0</td>
      <td>0.9993</td>
      <td>0.0014</td>
      <td>0.9980</td>
      <td>0.0012</td>
      <td>0.9968</td>
      <td>0.0029</td>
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
Случайный лес Исходные {'n_estimators': 96, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'class_weight': None}
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>cap-diameter</th>
      <th>stem-height</th>
      <th>stem-width</th>
      <th>cap-shape_c</th>
      <th>cap-shape_f</th>
      <th>cap-shape_o</th>
      <th>cap-shape_p</th>
      <th>cap-shape_s</th>
      <th>cap-shape_x</th>
      <th>cap-surface_e</th>
      <th>...</th>
      <th>habitat_g</th>
      <th>habitat_h</th>
      <th>habitat_l</th>
      <th>habitat_m</th>
      <th>habitat_p</th>
      <th>habitat_u</th>
      <th>habitat_w</th>
      <th>season_s</th>
      <th>season_u</th>
      <th>season_w</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>49233</th>
      <td>0.205583</td>
      <td>-0.074556</td>
      <td>-0.021130</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>38812</th>
      <td>0.038869</td>
      <td>0.464960</td>
      <td>0.506562</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>

<a name="test"></a>

## 6. Проверяем победителя и разбираем ошибки
Выбираем модель только по учебным фолдам. Теперь один раз проверяем её на отложенных грибах. Сравним с простым правилом, которое всегда выбирает самый частый класс.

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
    "Dummy": scores_p(y_test_enc, dummy.predict(X_test_raw)),
}).T
display(evaluation[METRIC_NAMES].round(4))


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
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>CV</th>
      <td>1.0000</td>
      <td>0.9996</td>
      <td>0.9993</td>
    </tr>
    <tr>
      <th>Test</th>
      <td>0.9999</td>
      <td>0.9996</td>
      <td>0.9993</td>
    </tr>
    <tr>
      <th>Dummy</th>
      <td>1.0000</td>
      <td>0.7132</td>
      <td>0.5542</td>
    </tr>
  </tbody>
</table>

```python
from sklearn.metrics import ConfusionMatrixDisplay

# Единица — класс p. В нижней левой клетке видны пропущенные p.
matrix = confusion_matrix(y_test_enc, test_pred, labels=[0, 1])
ConfusionMatrixDisplay(matrix, display_labels=["e", "p"]).plot(cmap="Blues", colorbar=False)
plt.show()
tn, fp, fn, tp = matrix.ravel()
print("Всего p:", tp + fn, "Нашли:", tp, "Пропустили:", fn)
print("Ошибочно записали в p:", fp)

# Возвращаемся к исходным строкам, чтобы посмотреть на конкретные ошибки.
missed = y_test_enc.eq(1) & (test_pred == 0)
display(X_test_raw.loc[missed, num_features + ["cap-color", "habitat"]].head())
# Убеждаемся, что для новой таблицы достаточно одного вызова всей цепочки.
assert np.array_equal(final_pipeline.predict(X_test_raw), test_pred)
```

![Результат 1](img/10_Warcraft-1.png)

```text
Всего p: 6759 Нашли: 6758 Пропустили: 1
Ошибочно записали в p: 5
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>cap-diameter</th>
      <th>stem-height</th>
      <th>stem-width</th>
      <th>cap-color</th>
      <th>habitat</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>29138</th>
      <td>4.01</td>
      <td>NaN</td>
      <td>5.54</td>
      <td>n</td>
      <td>d</td>
    </tr>
  </tbody>
</table>

### Что получили
Выбран случайный лес на исходных числовых полях и закодированных категориях. Из 6 759 строк с ответом p он нашёл 6 758. Одну строку пропустил, ещё пять строк с ответом e ошибочно отнёс к p. Всего шесть ошибок на 12 195 строках. У константы полнота даже выше, но она относит к p вообще все строки. Поэтому смотрим на обе ошибки и точность положительных прогнозов.

<a name="transfer"></a>

## 7. Что переносим на другой вариант

| Этап | В примере с грибами | В [отчёте по активности](Report_01.md) |
|---|---|---|
| Читаем ответ | Столбец class в общей таблице | Присоединяем activity из отдельного файла |
| Учитываем смысл пропусков | Для отсутствующей ножки ставим ноль | Пропуск датчика заполняем медианой по оси |
| Добавляем признаки | Отношение размера ножки к шляпке | В отчёте оставляем 12 исходных осей |
| Делим строки | StratifiedKFold сохраняет доли e и p | GroupKFold оставляет каждого человека в одной части |
| Выбираем модель | Находим как можно больше p и проверяем F1 | Считаем средний F1 четырёх действий |

Порядок вызовов один и тот же. Сначала готовим fold_features, затем вызываем prepare_variant_folds, score_folds и tune_pair. В конце подаём исходные строки в final_pipeline.predict. Для новых данных повторно fit не вызываем.
