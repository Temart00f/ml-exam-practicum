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

Создаём учебные заявки. У каждой есть стаж, город, сумма и ответ «была ли просрочка». Намеренно испортим одну сумму и скроем часть остальных, чтобы потом проверить, как их найти и восстановить.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

SEED = 42
# Локальный генератор делает случайные данные повторяемыми при запуске с начала.
rng = np.random.default_rng(SEED)
# Сумма связана со стажем. Это позволит проверить пользу соседей при заполнении.
df = pd.DataFrame(
    {
        # Верхняя граница исключается, поэтому стаж лежит от 1 до 59 месяцев.
        "months": rng.integers(1, 60, 600),
        # Вероятности соответствуют значениям в списке, включая отсутствие города.
        "city": rng.choice(["Омск", "Томск", "Пермь", None], 600, p=[0.5, 0.3, 0.15, 0.05]),
    }
)
# Увеличиваем ожидаемую сумму со стажем и добавляем случайный разброс.
df["amount"] = 1000 + df["months"] * 80 + rng.normal(0, 400, len(df))
df["late"] = (
    # Прибавка применяется только к строкам, где условие по городу истинно.
    df["amount"] + 900 * df["city"].eq("Пермь") + rng.normal(0, 850, len(df)) > 4800
# Переводим логический результат сравнения в метки 0 и 1.
).astype(int)
# Имитируем ошибку единиц в одной записи и пропуски в анкетах.
df.loc[4, "amount"] *= 20
# Случайно выбираем 15% индексов и скрываем у них только сумму.
df.loc[df.sample(frac=0.15, random_state=SEED).index, "amount"] = np.nan
# Смотрим типы и количество непустых значений в каждом поле.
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

Если в столбце 100 строк, из них 15 пустых, доля пропусков равна 15%. Если в 95 строках один и тот же город, доля самого частого значения равна 95%. Так видно, какие поля почти не различают заявки.

```python
# Считаем отсутствующие значения по каждому полю отдельно.
missing = df.isna().sum()
# Долю считаем от всех заявок. nunique по умолчанию исключает пропуски.
display(
    pd.DataFrame(
        {
            "пропусков": missing,
            # Делим число пропусков на размер таблицы, округляем только для показа.
            "доля, %": (100 * missing / len(df)).round(2),
            # Считаем кардинальность каждого столбца без пропусков.
            "различных": df.nunique(),
            # Применяем расчёт отдельно к каждому столбцу.
            "доля моды": df.apply(
                # Учитываем NaN как отдельное значение и берём максимальную относительную частоту.
                lambda x: x.value_counts(dropna=False, normalize=True).max()
            ),
        }
    )
)
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    # Исключаем просрочку из признаков, сохраняя её как отдельный ответ.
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

Вызов fit_imputer выбирает способ заполнения и запоминает всё нужное по учебным строкам. На выходе получаем другую функцию — fill. Позже передаём ей таблицу с пустотами и получаем таблицу с заполненными числами.

```python
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import mean_absolute_error


def fit_imputer(method, data, k=5):
    """Запоминает параметры train и возвращает функцию для заполнения новых строк."""
    # Соседи чувствительны к единицам. Масштаб запоминаем до заполнения.
    scaler = StandardScaler()
    # Запоминаем среднее и масштаб на переданных строках, оставляя NaN для заполнения.
    scaled = scaler.fit_transform(data[num_features])
    methods = {
        # Подставляем среднее всех известных значений соответствующего столбца.
        "среднее": SimpleImputer(strategy="mean"),
        # Медиана меньше сдвигается из-за одной завышенной суммы.
        "медиана": SimpleImputer(strategy="median"),
        # Для каждой пустоты используем значения k похожих строк.
        "KNNImputer": KNNImputer(n_neighbors=k),
        # Предсказываем пропущенные поля по остальным, ограничивая число проходов.
        "IterativeImputer": IterativeImputer(random_state=SEED, max_iter=20),
    }
    # Из словаря выбираем один способ и обучаем его на нормированных данных.
    imputer = methods[method].fit(scaled)

    def fill(part):
        """Сохраняет индекс, имена полей и исходные единицы измерения."""
        # Применяем сохранённую шкалу и заполнение без повторного обучения.
        values = imputer.transform(scaler.transform(part[num_features]))
        return pd.DataFrame(
            # Возвращаем значения из стандартной шкалы в исходные единицы и восстанавливаем индекс.
            scaler.inverse_transform(values), index=part.index, columns=num_features
        )

    # Без скобок возвращаем функцию. Позже вызов fill(таблица) заполнит пропуски по уже запомненным правилам.
    return fill
```

Прячем суммы, которые на самом деле известны. Если скрыли 1000, а метод восстановил 850, ошибка равна 150. Считаем такую ошибку для каждой скрытой суммы и усредняем. Чем меньше MAE, тем точнее восстановление.

```python
# Делим только train. У проверяемой части суммы должны быть известны до маскирования.
fit_part, check_part = train_test_split(X_train, test_size=0.25, random_state=SEED)
# Оставляем проверочные строки, для которых есть истинная сумма.
check_part = check_part.dropna(subset=["amount"])
# Копия защищает эталонные значения от последующего изменения.
hidden = check_part.copy()
# Скрываем весь проверяемый столбец, оставляя стаж доступным.
hidden["amount"] = np.nan
rows = []
# Сравниваем способы на одной маске, меняя k только для соседей.
for method, k in [
    ("среднее", 5),
    ("медиана", 5),
    ("KNNImputer", 3),
    ("KNNImputer", 10),
    ("IterativeImputer", 5),
]:
    # Оцениваем параметры заполнения без доступа к контрольным суммам.
    fill = fit_imputer(method, fit_part, k)
    # Из восстановленной таблицы выбираем только проверяемое поле.
    restored = fill(hidden)["amount"]
    # Все методы получили одни и те же скрытые позиции.
    rows.append(
        [
            method,
            # Число соседей имеет смысл лишь для KNN, в других строках оставляем пустую ячейку.
            k if method == "KNNImputer" else None,
            # Усредняем абсолютную разницу между известными и восстановленными суммами.
            mean_absolute_error(check_part["amount"], restored),
            # Проверяем, сохранился ли разброс после заполнения.
            restored.std(),
        ]
    )
result = pd.DataFrame(
    rows, columns=["Метод", "k", "MAE", "Стандартное отклонение"]
# Первой показываем минимальную ошибку восстановления.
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

Если нижняя четверть значений заканчивается на 10, а верхняя начинается с 30, ширина средней половины равна 20. Метод IQR отступит на 30 в обе стороны. Всё ниже −20 или выше 60 пометим для проверки.

```python
def fit_bounds(X, method, z_threshold=3):
    """Вычисляет границы только по строкам обучения."""
    bounds = {}
    for col in num_features:
        # Исключаем пустоты при вычислении границ конкретного признака.
        x = X[col].dropna()
        if method == "IQR":
            # Находим две границы. Ниже первой лежит примерно четверть значений, выше второй — ещё четверть.
            q1, q3 = x.quantile([0.25, 0.75])
            # Расширяем границы квартилей на полтора межквартильных размаха.
            margin = 1.5 * (q3 - q1)
            # Расширяем квартильный интервал в обе стороны на рассчитанный отступ.
            bounds[col] = (q1 - margin, q3 + margin)
        elif method == "Z-score":
            # 3 стандартных отклонения уместны для примерно симметричных данных.
            margin = z_threshold * x.std()
            # Строим симметричный интервал относительно среднего.
            bounds[col] = (x.mean() - margin, x.mean() + margin)
        else:
            raise ValueError(method)
    return bounds


def flag_outliers(X, bounds):
    """Возвращает маску по каждому признаку. NaN проверяется отдельно."""
    flags = {}
    # Распаковываем имя поля и две ранее вычисленные границы.
    for col, (low, high) in bounds.items():
        # Инвертируем проверку диапазона и исключаем из подозрительных все пропуски.
        flags[col] = X[col].notna() & ~X[col].between(low, high)
    # Получаем таблицу того же размера по строкам. True отмечает подозрительное значение, False — остальные.
    return pd.DataFrame(flags, index=X.index)
```

Сначала смотрим на каждый столбец отдельно. Затем ищем необычные сочетания. Например, большая сумма сама по себе может быть обычной, но у клиента со стажем один месяц встречаться очень редко.

```python
from sklearn.ensemble import IsolationForest

for method in ["IQR", "Z-score"]:
    # Для каждого способа заново вычисляем допустимые интервалы на обучении.
    bounds = fit_bounds(X_train, method)
    # Сравниваем каждое значение со своей парой границ.
    flags = flag_outliers(X_train, bounds)
    print(method, flags.sum().to_dict())
    # Оставляем строки, вышедшие за границы хотя бы по одному полю.
    display(X_train.loc[flags.any(axis=1)].head(3))

# Альтернатива удалению — ограничение значений по границам train.
low, high = fit_bounds(X_train, "IQR")["amount"]
# Значения за пределами интервала заменяем ближайшей границей.
clipped = X_train["amount"].clip(lower=low, upper=high)
# IsolationForest видит сочетания полей. Короткий путь изоляции даёт подозрение на аномалию.
detector = make_pipeline(SimpleImputer(strategy="median"), IsolationForest(random_state=SEED))
# Обучаем детектор без передачи меток просрочки.
detector.fit(X_train[num_features])
# Чем меньше значение функции решения, тем необычнее строка для леса.
risk = pd.Series(detector.decision_function(X_train[num_features]), index=X_train.index)
# Выбираем три наименьших оценки нормальности и возвращаемся к исходным строкам.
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

Город нужно представить числами. One-Hot создаёт отдельные столбцы «это Омск?» и «это Томск?». Ordinal даёт городам номера. Target использует сглаженную долю просрочек среди других заявок из того же города.

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer


def make_encoder(name):
    """Создаёт новый кодировщик для конкретного опыта."""
    if name == "One-Hot":
        # Получаем плотную таблицу индикаторов, неизвестные уровни кодируются нулями.
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "Ordinal":
        # Резервируем −1 для значений, которых не было при обучении.
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "Target":
        # При обучении делим строки на четыре части. Для каждой части берём ответы из трёх остальных, чтобы строка не выдала сама себя.
        return TargetEncoder(target_type="binary", cv=4, random_state=SEED)
    raise ValueError(name)


def make_variant_preprocessing(variant, scaler_name, strategy="constant"):
    """Разделяет числа и категории. Каждая ветка обучается на своём наборе полей."""
    scalers = {
        # Вычитаем среднее и делим на стандартное отклонение.
        "standard": StandardScaler(),
        # Используем медиану и межквартильный размах для устойчивости к крайним значениям.
        "robust": RobustScaler(),
        # Приводим обучающий диапазон каждого поля к интервалу от 0 до 1.
        "minmax": MinMaxScaler(),
    }
    numeric = make_pipeline(
        # Сохраняем факт пропуска отдельным флагом перед масштабированием.
        SimpleImputer(strategy="median", add_indicator=True), scalers[scaler_name]
    )
    # None в демонстрационной таблице приводим к обычному NaN перед вызовом.
    filler = (
        # У пропусков появится собственная категория unknown.
        SimpleImputer(strategy=strategy, fill_value="unknown")
        if strategy == "constant"
        # При выборе моды используем наиболее частый известный город.
        else SimpleImputer(strategy=strategy)
    )
    # Кодировщик получит категории уже после заполнения.
    categorical = make_pipeline(filler, make_encoder(variant))
    return ColumnTransformer(
        # Обрабатываем две группы полей раздельно и объединяем полученные признаки.
        [("num", numeric, num_features), ("cat", categorical, cat_features)]
    )
```

Чтобы понять, помог ли способ записи города, оставляем ту же модель и те же проверочные строки. Затем отдельно проверяем, что изменится, если поменять шкалу чисел или способ заполнения пустых городов.

```python
# Приводим пустые значения Python к представлению пропуска, ожидаемому sklearn.
X_train = X_train.fillna(np.nan)
# Одинаковое зерно сохраняет состав четырёх фолдов для всех вариантов.
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)


def encoder_cv(name, scaler="standard", strategy="constant"):
    """Сравнивает обработку при неизменной логистической регрессии."""
    # Собираем конкретную комбинацию кодирования, масштаба и заполнения.
    prep = make_variant_preprocessing(name, scaler, strategy)
    # Фиксируем классификатор, чтобы сравнивать именно предобработку.
    model = make_pipeline(prep, LogisticRegression(max_iter=1500))
    scores = cross_val_score(
        # Считаем F1 положительного класса и сразу сообщаем об ошибках обучения.
        model, X_train, y_train, cv=cv, scoring="f1", error_score="raise"
    )
    # Возвращаем настройки вместе со средним F1 и разбросом по фолдам.
    return [name, scaler, strategy, scores.mean(), scores.std()]


# Сначала меняем только способ представления категорий.
rows = [encoder_cv(name) for name in ["One-Hot", "Ordinal", "Target"]]
# Изменяем один фактор за раз относительно One-Hot + standard + unknown.
rows.extend(
    [
        # Проверяем устойчивую шкалу при прежнем кодировании.
        encoder_cv("One-Hot", "robust"),
        # Проверяем шкалу от нуля до единицы при том же One-Hot.
        encoder_cv("One-Hot", "minmax"),
        # Меняем отдельную категорию пропуска на самый частый город.
        encoder_cv("One-Hot", strategy="most_frequent"),
    ]
)
display(
    pd.DataFrame(rows, columns=["Код", "Шкала", "Пропуск", "F1", "Разброс"]).sort_values(
        # Сначала выводим варианты с наибольшим средним F1.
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

Если Омск встретился в 60 из 100 учебных заявок, Count запишет 60, а Frequency — 0,6. Для нового города получится 0. Ниже проверяем другой подход и даём CatBoost сам текст города.

```python
from catboost import CatBoostClassifier

# Строим словарь частот городов с отдельным ключом для пропуска.
counts = X_train["city"].fillna("unknown").value_counts()
# Для незнакомого города частота равна нулю. Справочник строим на train.
new = pd.Series(["Омск", "Казань", None]).fillna("unknown")
display(
    pd.DataFrame(
        {
            "город": new,
            # Заменяем город числом появлений, а отсутствующий в словаре ключ нулём.
            "count": new.map(counts).fillna(0),
            # Делим частоту на размер train и подставляем долю по названию города.
            "frequency": new.map(counts / len(X_train)).fillna(0),
        }
    )
)


def catboost_data(data):
    """CatBoost допускает NaN в числах, категориальные пропуски делаем явными."""
    result = data.copy()
    # Заменяем пропуски до преобразования в строки, чтобы не получить категорию nan.
    result["city"] = result["city"].fillna("unknown").astype(str)
    return result


from sklearn.metrics import f1_score

scores = []
# Готовим данные один раз, поскольку замена фиксированной строкой не зависит от статистики.
data = catboost_data(X_train)
# split возвращает позиции строк. У исходной таблицы сохранён старый индекс, поэтому нужен iloc.
for train_idx, valid_idx in cv.split(data, y_train):
    model = CatBoostClassifier(
        # Ограничиваем ансамбль шестьюдесятью последовательными шагами.
        iterations=60,
        # Глубина определяет сложность разбиений каждого дерева.
        depth=4,
        # Фиксируем случайность внутри CatBoost отдельно от разбиения.
        random_seed=SEED,
        verbose=False,
        # Отключаем создание служебной папки catboost_info.
        allow_writing_files=False,
        # Ограничиваем параллельную работу двумя потоками.
        thread_count=2,
    )
    # Передаём названия категориальных полей, чтобы модель обработала их самостоятельно.
    model.fit(data.iloc[train_idx], y_train.iloc[train_idx], cat_features=cat_features)
    # Предсказываем только для строк, оставленных вне текущего обучения.
    predicted = model.predict(data.iloc[valid_idx])
    # Сохраняем F1 именно текущего фолда для оценки разброса.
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
