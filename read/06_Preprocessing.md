[← Все темы](../README.md) · [Ноутбук](../06_Preprocessing.ipynb)

# Практикум · как выбрать предобработку

**Содержание**

- [1. Первичный анализ и отложенные данные](#s1)
- [2. Сравнение способов заполнения](#s2)
- [3. IQR, Z-score и многомерные аномалии](#s3)
- [4. Категории и масштабирование на одинаковых фолдах](#s4)
- [5. Много редких значений](#s5)


**Задача.** Для каждой заявки известны сумма, стаж и город. Нужно оценить риск просрочки. Файл условный, все числа создаются ниже. В каждой части сначала строим метод, затем вызываем его на одинаковых строках и проверяем результат. В реальной работе замените первую ячейку на чтение своего файла.

<a name="s1"></a>


## 1. Первичный анализ и отложенные данные

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

SEED = 42
rng = np.random.default_rng(SEED)
# Сумма связана со стажем. Это позволит проверить пользу соседей при заполнении.
df = pd.DataFrame(
    {
        "months": rng.integers(1, 60, 600),
        "city": rng.choice(["Омск", "Томск", "Пермь", None], 600, p=[0.5, 0.3, 0.15, 0.05]),
    }
)
df["amount"] = 1000 + df["months"] * 80 + rng.normal(0, 400, len(df))
df["late"] = (
    df["amount"] + 900 * df["city"].eq("Пермь") + rng.normal(0, 850, len(df)) > 4800
).astype(int)
# Имитируем ошибку единиц в одной записи и пропуски в анкетах.
df.loc[4, "amount"] *= 20
df.loc[df.sample(frac=0.15, random_state=SEED).index, "amount"] = np.nan
df.info()
display(df.head(), df["late"].value_counts(normalize=True))
```

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 600 entries, 0 to 599
Data columns (total 4 columns):
 #   Column  Non-Null Count  Dtype
---  ------  --------------  -----
 0   months  600 non-null    int64
 1   city    570 non-null    object
 2   amount  510 non-null    float64
 3   late    600 non-null    int32
dtypes: float64(1), int32(1), int64(1), object(1)
memory usage: 16.5+ KB
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>months</th>
      <th>city</th>
      <th>amount</th>
      <th>late</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>6</td>
      <td>Томск</td>
      <td>1246.050346</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>46</td>
      <td>Омск</td>
      <td>4661.365092</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>39</td>
      <td>Томск</td>
      <td>NaN</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>26</td>
      <td>Томск</td>
      <td>2676.842820</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>26</td>
      <td>Пермь</td>
      <td>67394.261420</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

```text
late
0    0.78
1    0.22
Name: proportion, dtype: float64
```

```python
missing = df.isna().sum()
# Долю считаем от всех заявок. nunique по умолчанию исключает пропуски.
display(
    pd.DataFrame(
        {
            "пропусков": missing,
            "доля, %": (100 * missing / len(df)).round(2),
            "различных": df.nunique(),
            "доля моды": df.apply(
                lambda x: x.value_counts(dropna=False, normalize=True).max()
            ),
        }
    )
)
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns="late"), df["late"], test_size=0.2, stratify=df["late"], random_state=SEED
)
num_features = ["months", "amount"]
cat_features = ["city"]
# Сравниваем доли пропусков внутри классов. Сильное различие подскажет добавить флаг.
display(X_train.isna().groupby(y_train).mean())
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>пропусков</th>
      <th>доля, %</th>
      <th>различных</th>
      <th>доля моды</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>months</th>
      <td>0</td>
      <td>0.0</td>
      <td>59</td>
      <td>0.028333</td>
    </tr>
    <tr>
      <th>city</th>
      <td>30</td>
      <td>5.0</td>
      <td>3</td>
      <td>0.491667</td>
    </tr>
    <tr>
      <th>amount</th>
      <td>90</td>
      <td>15.0</td>
      <td>510</td>
      <td>0.150000</td>
    </tr>
    <tr>
      <th>late</th>
      <td>0</td>
      <td>0.0</td>
      <td>2</td>
      <td>0.780000</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>months</th>
      <th>city</th>
      <th>amount</th>
    </tr>
    <tr>
      <th>late</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.0</td>
      <td>0.066845</td>
      <td>0.168449</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.0</td>
      <td>0.028302</td>
      <td>0.132075</td>
    </tr>
  </tbody>
</table>

<a name="s2"></a>


## 2. Сравнение способов заполнения
Нельзя посчитать ошибку в ячейке, где правильное значение неизвестно. Внутри train прячем часть известных сумм и сравниваем восстановленные с оригиналом. MAE показывает типичную величину промаха в денежных единицах. Это имитация случайного исчезновения данных. Если сумму скрывают преимущественно крупные заёмщики, опыт на случайных строках будет слишком оптимистичным.

```python
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import mean_absolute_error


def fit_imputer(method, data, k=5):
    """Запоминает параметры train и возвращает функцию для заполнения новых строк."""
    # Соседи чувствительны к единицам. Масштаб запоминаем до заполнения.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[num_features])
    methods = {
        "среднее": SimpleImputer(strategy="mean"),
        "медиана": SimpleImputer(strategy="median"),
        "KNNImputer": KNNImputer(n_neighbors=k),
        "IterativeImputer": IterativeImputer(random_state=SEED, max_iter=20),
    }
    imputer = methods[method].fit(scaled)

    def fill(part):
        """Сохраняет индекс, имена полей и исходные единицы измерения."""
        values = imputer.transform(scaler.transform(part[num_features]))
        return pd.DataFrame(
            scaler.inverse_transform(values), index=part.index, columns=num_features
        )

    return fill
```

```python
# Делим только train. У проверяемой части суммы должны быть известны до маскирования.
fit_part, check_part = train_test_split(X_train, test_size=0.25, random_state=SEED)
check_part = check_part.dropna(subset=["amount"])
hidden = check_part.copy()
hidden["amount"] = np.nan
rows = []
for method, k in [
    ("среднее", 5),
    ("медиана", 5),
    ("KNNImputer", 3),
    ("KNNImputer", 10),
    ("IterativeImputer", 5),
]:
    fill = fit_imputer(method, fit_part, k)
    restored = fill(hidden)["amount"]
    # Все методы получили одни и те же скрытые позиции.
    rows.append(
        [
            method,
            k if method == "KNNImputer" else None,
            mean_absolute_error(check_part["amount"], restored),
            restored.std(),
        ]
    )
result = pd.DataFrame(
    rows, columns=["Метод", "k", "MAE", "Стандартное отклонение"]
).sort_values("MAE")
display(result.round(2))
print("Минимальная ошибка восстановления:", result.iloc[0]["Метод"])
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Метод</th>
      <th>k</th>
      <th>MAE</th>
      <th>Стандартное отклонение</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>IterativeImputer</td>
      <td>NaN</td>
      <td>378.14</td>
      <td>1233.73</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNNImputer</td>
      <td>10.0</td>
      <td>514.13</td>
      <td>1642.94</td>
    </tr>
    <tr>
      <th>2</th>
      <td>KNNImputer</td>
      <td>3.0</td>
      <td>1011.18</td>
      <td>3800.69</td>
    </tr>
    <tr>
      <th>0</th>
      <td>среднее</td>
      <td>NaN</td>
      <td>1174.64</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>1</th>
      <td>медиана</td>
      <td>NaN</td>
      <td>1202.11</td>
      <td>0.00</td>
    </tr>
  </tbody>
</table>

```text
Минимальная ошибка восстановления: IterativeImputer
```

### Как выбрать
На скрытых суммах IterativeImputer получил MAE 378,14, а KNN с десятью соседями — 514,13. При трёх соседях ошибка выросла до 1011,18. Проверьте влияние единичной аномально крупной суммы на локальные средние.

Среднее удобно при симметрии. Медиана меньше сдвигается из-за ошибки единиц. Обе константы убирают разброс восстановленной части. KNN усредняет ближайшие строки, при одном доступном признаке близость определяется только стажем. IterativeImputer строит модель одного поля по другим. При единственной неполной колонке здесь решается одна подзадача регрессии. Проверьте и качество конечного классификатора. При структурном отсутствии, например отсутствии стажа у нового клиента, задайте отдельный флаг и согласованное значение по смыслу.

<a name="s3"></a>


## 3. IQR, Z-score и многомерные аномалии

```python
def fit_bounds(X, method, z_threshold=3):
    """Вычисляет границы только по строкам обучения."""
    bounds = {}
    for col in num_features:
        x = X[col].dropna()
        if method == "IQR":
            q1, q3 = x.quantile([0.25, 0.75])
            margin = 1.5 * (q3 - q1)
            bounds[col] = (q1 - margin, q3 + margin)
        elif method == "Z-score":
            # 3 стандартных отклонения уместны для примерно симметричных данных.
            margin = z_threshold * x.std()
            bounds[col] = (x.mean() - margin, x.mean() + margin)
        else:
            raise ValueError(method)
    return bounds


def flag_outliers(X, bounds):
    """Возвращает маску по каждому признаку. NaN проверяется отдельно."""
    flags = {}
    for col, (low, high) in bounds.items():
        flags[col] = X[col].notna() & ~X[col].between(low, high)
    return pd.DataFrame(flags, index=X.index)
```

```python
from sklearn.ensemble import IsolationForest

for method in ["IQR", "Z-score"]:
    bounds = fit_bounds(X_train, method)
    flags = flag_outliers(X_train, bounds)
    print(method, flags.sum().to_dict())
    display(X_train.loc[flags.any(axis=1)].head(3))

# Альтернатива удалению — ограничение значений по границам train.
low, high = fit_bounds(X_train, "IQR")["amount"]
clipped = X_train["amount"].clip(lower=low, upper=high)
# IsolationForest видит сочетания полей. Короткий путь изоляции даёт подозрение на аномалию.
detector = make_pipeline(SimpleImputer(strategy="median"), IsolationForest(random_state=SEED))
detector.fit(X_train[num_features])
risk = pd.Series(detector.decision_function(X_train[num_features]), index=X_train.index)
display(X_train.loc[risk.nsmallest(3).index])
```

```text
IQR {'months': 0, 'amount': 1}
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>months</th>
      <th>city</th>
      <th>amount</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>26</td>
      <td>Пермь</td>
      <td>67394.26142</td>
    </tr>
  </tbody>
</table>

```text
Z-score {'months': 0, 'amount': 1}
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>months</th>
      <th>city</th>
      <th>amount</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>26</td>
      <td>Пермь</td>
      <td>67394.26142</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>months</th>
      <th>city</th>
      <th>amount</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>26</td>
      <td>Пермь</td>
      <td>67394.261420</td>
    </tr>
    <tr>
      <th>574</th>
      <td>1</td>
      <td>Томск</td>
      <td>523.725828</td>
    </tr>
    <tr>
      <th>414</th>
      <td>2</td>
      <td>Томск</td>
      <td>354.358962</td>
    </tr>
  </tbody>
</table>

### Решение
Сначала проверьте единицы подозрительной суммы. Для подтверждённой ошибки исправьте единицы либо замените значение на пропуск. Для реальной крупной заявки сохраните наблюдение. Отрицательный decision_function у IsolationForest означает метку выброса при текущем пороге. Три наименьших значения — очередь на проверку. Сравните исходные и ограниченные данные по CV, вычисляя границы заново внутри каждого фолда. Тестовые строки из оценки не удаляют.

<a name="s4"></a>


## 4. Категории и масштабирование на одинаковых фолдах
Мода подставляет самый частый город. Значение unknown сохраняет информацию об отсутствии. Для номинальных полей One-Hot не задаёт порядка. Ordinal здесь контрольный пример произвольного ранга. TargetEncoder сглаживает среднюю цель по категории. На обучении вызывайте fit_transform внутри Pipeline, чтобы получить кодировки по внутренним фолдам. У повторяющихся клиентов и временных рядов нужны собственные разбиения по людям или прошлому.

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer


def make_encoder(name):
    """Создаёт новый кодировщик для конкретного опыта."""
    if name == "One-Hot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "Ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "Target":
        return TargetEncoder(target_type="binary", cv=4, random_state=SEED)
    raise ValueError(name)


def make_variant_preprocessing(variant, scaler_name, strategy="constant"):
    """Разделяет числа и категории. Каждая ветка обучается на своём наборе полей."""
    scalers = {
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "minmax": MinMaxScaler(),
    }
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), scalers[scaler_name]
    )
    # None в демонстрационной таблице приводим к обычному NaN перед вызовом.
    filler = (
        SimpleImputer(strategy=strategy, fill_value="unknown")
        if strategy == "constant"
        else SimpleImputer(strategy=strategy)
    )
    categorical = make_pipeline(filler, make_encoder(variant))
    return ColumnTransformer(
        [("num", numeric, num_features), ("cat", categorical, cat_features)]
    )
```

```python
X_train = X_train.fillna(np.nan)
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)


def encoder_cv(name, scaler="standard", strategy="constant"):
    """Сравнивает обработку при неизменной логистической регрессии."""
    prep = make_variant_preprocessing(name, scaler, strategy)
    model = make_pipeline(prep, LogisticRegression(max_iter=1500))
    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="f1", error_score="raise"
    )
    return [name, scaler, strategy, scores.mean(), scores.std()]


rows = [encoder_cv(name) for name in ["One-Hot", "Ordinal", "Target"]]
# Изменяем один фактор за раз относительно One-Hot + standard + unknown.
rows.extend(
    [
        encoder_cv("One-Hot", "robust"),
        encoder_cv("One-Hot", "minmax"),
        encoder_cv("One-Hot", strategy="most_frequent"),
    ]
)
display(
    pd.DataFrame(rows, columns=["Код", "Шкала", "Пропуск", "F1", "Разброс"]).sort_values(
        "F1", ascending=False
    )
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Код</th>
      <th>Шкала</th>
      <th>Пропуск</th>
      <th>F1</th>
      <th>Разброс</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>One-Hot</td>
      <td>standard</td>
      <td>constant</td>
      <td>0.642890</td>
      <td>0.074591</td>
    </tr>
    <tr>
      <th>5</th>
      <td>One-Hot</td>
      <td>standard</td>
      <td>most_frequent</td>
      <td>0.624468</td>
      <td>0.069798</td>
    </tr>
    <tr>
      <th>3</th>
      <td>One-Hot</td>
      <td>robust</td>
      <td>constant</td>
      <td>0.623430</td>
      <td>0.085242</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Target</td>
      <td>standard</td>
      <td>constant</td>
      <td>0.614583</td>
      <td>0.107751</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ordinal</td>
      <td>standard</td>
      <td>constant</td>
      <td>0.588243</td>
      <td>0.073568</td>
    </tr>
    <tr>
      <th>4</th>
      <td>One-Hot</td>
      <td>minmax</td>
      <td>constant</td>
      <td>0.555126</td>
      <td>0.114278</td>
    </tr>
  </tbody>
</table>

<a name="s5"></a>


## 5. Много редких значений
Count и Frequency Encoding присваивают число появлений или долю. Одинаково частые города становятся неразличимыми. Для обычной номинальной категории можно объединить редкие уровни через min_frequency. Для CatBoost передайте имена категорий напрямую и замените пустые значения строкой. Его упорядоченные статистики используют предшествующие объекты в перестановках, а простой groupby по всей цели раскрывает собственный ответ.

```python
from catboost import CatBoostClassifier

counts = X_train["city"].fillna("unknown").value_counts()
# Для незнакомого города частота равна нулю. Справочник строим на train.
new = pd.Series(["Омск", "Казань", None]).fillna("unknown")
display(
    pd.DataFrame(
        {
            "город": new,
            "count": new.map(counts).fillna(0),
            "frequency": new.map(counts / len(X_train)).fillna(0),
        }
    )
)


def catboost_data(data):
    """CatBoost допускает NaN в числах, категориальные пропуски делаем явными."""
    result = data.copy()
    result["city"] = result["city"].fillna("unknown").astype(str)
    return result


from sklearn.metrics import f1_score

scores = []
data = catboost_data(X_train)
# split возвращает позиции строк. У исходной таблицы сохранён старый индекс, поэтому нужен iloc.
for train_idx, valid_idx in cv.split(data, y_train):
    model = CatBoostClassifier(
        iterations=60,
        depth=4,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    model.fit(data.iloc[train_idx], y_train.iloc[train_idx], cat_features=cat_features)
    predicted = model.predict(data.iloc[valid_idx])
    scores.append(f1_score(y_train.iloc[valid_idx], predicted))
print("CatBoost, F1 по фолдам:", np.round(scores, 3), "среднее", round(np.mean(scores), 3))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>город</th>
      <th>count</th>
      <th>frequency</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Омск</td>
      <td>233.0</td>
      <td>0.485417</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Казань</td>
      <td>0.0</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>unknown</td>
      <td>28.0</td>
      <td>0.058333</td>
    </tr>
  </tbody>
</table>

```text
CatBoost, F1 по фолдам: [0.667 0.567 0.769 0.609] среднее 0.653
```

### Итог
При близких F1 смотрите на разброс и сложность переноса. Для трёх городов достаточно проверить One-Hot. Для тысяч значений оцените частоты, сглаженный TargetEncoder и CatBoost на тех же фолдах. Сравнение CatBoost меняет одновременно модель и кодирование. Весь выигрыш нельзя приписать кодировщику.
