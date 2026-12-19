[← Все темы](../README.md) · [Ноутбук](../01_Data.ipynb)

# От сырых таблиц до Pipeline

**Содержание**

- [1. Как обнаружить разделитель и не сдвинуть ответы](#s1)
- [2. Пропуски, типы и повторы](#s2)
- [3. Сначала определите, что модель увидит впервые](#s3)
- [4. Числа и категории в одной модели](#s4)
- [5. Что проверить перед сдачей](#s5)


**Когда открывать** — CSV с неожиданным разделителем, отдельные метки, пропуски, категории, повторяющиеся люди или даты. pandas отвечает за таблицы, NumPy за числа, sklearn за обучаемые преобразования.

[Загрузка](#load) · [Аудит](#audit) · [Разделение](#split) · [Признаки](#prep)

<a name="load"></a>

<a name="s1"></a>


## 1. Как обнаружить разделитель и не сдвинуть ответы
Если вместо таблицы получился один столбец, прочитайте заголовок как текст. Для русской выгрузки возможны encoding='cp1251', sep=';' и decimal=','. Идентификаторы с ведущими нулями сразу читайте как string. Для Excel подойдёт pd.read_excel с sheet_name и openpyxl. Сразу проверьте форму, несколько записей и типы.

Если после чтения видишь один длинный столбец с символами $, проверь sep. В этой задаче именно $ разделяет соседние значения. Название активности лежит в другом файле, и ответ из строки 15 относится к измерениям из строки 15.

```python
# До чтения проверяем первую строку. Иначе неверный разделитель даст один длинный столбец.
from pathlib import Path
import numpy as np
import pandas as pd

# utf-8-sig убирает возможную метку BOM из начала первого заголовка.
with Path("data.csv").open(encoding="utf-8-sig") as file:
    print(file.readline().strip())
data = pd.read_csv(
    # Указываем разделитель, сохраняем ID строкой и распознаём дополнительные обозначения пропусков.
    "data.csv", sep="$", dtype={"subj_id": "string"}, na_values=["?", "нет данных"]
)
labels = pd.read_csv("labels.csv")
# До объединения проверяем длину и порядок индексов обеих таблиц.
assert len(data) == len(labels) and data.index.equals(labels.index)
# axis=1 добавляет столбцы справа, сопоставляя строки по индексу.
df = pd.concat([data, labels], axis=1)
print(df.shape)
display(df[["time_s", "lw_x", "lw_y", "activity"]].sample(3, random_state=42))
# Смотрим типы и количество непустых значений в каждом поле.
df.info()
```

```text
time_s$lw_x$lw_y$lw_z$lh_x$lh_y$lh_z$la_x$la_y$la_z$ra_x$ra_y$ra_z$subj_id$gender$age$height_in$weight_lbs$race$right_handed
(4000, 21)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>time_s</th>
      <th>lw_x</th>
      <th>lw_y</th>
      <th>activity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>555</th>
      <td>1883.31</td>
      <td>-0.953</td>
      <td>0.301</td>
      <td>driving</td>
    </tr>
    <tr>
      <th>3491</th>
      <td>394.51</td>
      <td>-0.105</td>
      <td>-1.301</td>
      <td>descending stairs</td>
    </tr>
    <tr>
      <th>527</th>
      <td>1835.95</td>
      <td>-0.887</td>
      <td>0.223</td>
      <td>driving</td>
    </tr>
  </tbody>
</table>

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 4000 entries, 0 to 3999
Data columns (total 21 columns):
 #   Column        Non-Null Count  Dtype  
---  ------        --------------  -----  
 0   time_s        4000 non-null   float64
 1   lw_x          3783 non-null   float64
 2   lw_y          3802 non-null   float64
 3   lw_z          3819 non-null   float64
 4   lh_x          3774 non-null   float64
 5   lh_y          3803 non-null   float64
 6   lh_z          3814 non-null   float64
 7   la_x          3805 non-null   float64
 8   la_y          3785 non-null   float64
 9   la_z          3803 non-null   float64
 10  ra_x          3813 non-null   float64
 11  ra_y          3794 non-null   float64
 12  ra_z          3818 non-null   float64
 13  subj_id       4000 non-null   string 
 14  gender        4000 non-null   object 
 15  age           4000 non-null   int64  
 16  height_in     3833 non-null   float64
 17  weight_lbs    3816 non-null   float64
 18  race          4000 non-null   object 
 19  right_handed  4000 non-null   int64  
 20  activity      4000 non-null   object 
dtypes: float64(15), int64(2), object(3), string(1)
memory usage: 656.4+ KB
```

### Если есть ключ
По позиции соединяйте только гарантированно синхронные файлы. merge нужен, когда строки перемешаны. Для справочника «много записей — один человек» задайте many_to_one. Повтор ключа справа вызовет ошибку вместо размножения строк. Для уникальных записей с обеих сторон укажите one_to_one. Проверяйте пустые ключи до слияния, pandas может сопоставить два пропуска.

У клиента 01 две покупки и один город. После объединения город должен появиться у обеих покупок. Если в справочнике две строки для клиента 01, одна покупка может превратиться в две. validate ловит эту ошибку.

```python
# Один клиент может дать несколько событий. Проверка many_to_one запрещает повторы ключа в справочнике.
events = pd.DataFrame({"id": ["01", "02", "01"], "value": [3, 7, 5]})
people = pd.DataFrame({"id": ["02", "01"], "city": ["Омск", "Томск"]})
# К каждой покупке дописываем город по id. Если город не найден, покупка останется, а поле города будет пустым.
joined = events.merge(people, on="id", how="left", validate="many_to_one", indicator=True)
# Значение both означает, что id найден в обеих таблицах. all требует этого для каждой покупки.
assert joined._merge.eq("both").all()
display(joined, joined.groupby("city").value.agg(["size", "mean", "median"]))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>id</th>
      <th>value</th>
      <th>city</th>
      <th>_merge</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>01</td>
      <td>3</td>
      <td>Томск</td>
      <td>both</td>
    </tr>
    <tr>
      <th>1</th>
      <td>02</td>
      <td>7</td>
      <td>Омск</td>
      <td>both</td>
    </tr>
    <tr>
      <th>2</th>
      <td>01</td>
      <td>5</td>
      <td>Томск</td>
      <td>both</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>size</th>
      <th>mean</th>
      <th>median</th>
    </tr>
    <tr>
      <th>city</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Омск</th>
      <td>1</td>
      <td>7.0</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>Томск</th>
      <td>2</td>
      <td>4.0</td>
      <td>4.0</td>
    </tr>
  </tbody>
</table>

<a name="audit"></a>

<a name="s2"></a>


## 2. Пропуски, типы и повторы
size считает все записи, count пропускает NaN. Уникальность около 100% у текста подсказывает проверить, не является ли он ID. Константа бесполезна для разделения строк. Для дискретной цели смотрите абсолютные числа и доли, для непрерывной — квантили и гистограмму. Код класса 0/1/2 может храниться как число.

Представь две строки с одинаковыми измерениями. Если совпали и ответы, это возможный дубль. Если у одной строки ответ «ходьба», а у другой «вождение», надо выяснить, какой записи можно верить.

```python
# Сравниваем число пустот и уникальных значений. Отдельно проверяем совпадение всех полей при разных ответах.
audit = pd.DataFrame(
    {
        # Выводим типы столбцов для поиска чисел, прочитанных как текст.
        "тип": df.dtypes,
        # Сумма логических значений даёт количество пропусков в каждом поле.
        "пусто": df.isna().sum(),
        # Среднее маски пропусков даёт долю, умножение на 100 переводит её в проценты.
        "доля %": df.isna().mean() * 100,
        # Считаем разные значения без NaN, чтобы заметить константы и возможные ключи.
        "разных": df.nunique(),
    }
)
display(audit.sort_values("пусто", ascending=False))
display(df.activity.value_counts(dropna=False, normalize=True))
# keep=False показывает все экземпляры повтора, включая первый.
display(df.loc[df.duplicated(keep=False), ["time_s", "lw_x", "lw_y", "activity"]])
print(
    "Разные ответы на один набор полей:",
    # Группируем одинаковые входы с учётом пустот и ищем группы с несколькими ответами.
    (df.groupby(list(data), dropna=False).activity.nunique() > 1).sum(),
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>тип</th>
      <th>пусто</th>
      <th>доля %</th>
      <th>разных</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>lh_x</th>
      <td>float64</td>
      <td>226</td>
      <td>5.650</td>
      <td>435</td>
    </tr>
    <tr>
      <th>lw_x</th>
      <td>float64</td>
      <td>217</td>
      <td>5.425</td>
      <td>575</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>float64</td>
      <td>215</td>
      <td>5.375</td>
      <td>781</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>float64</td>
      <td>206</td>
      <td>5.150</td>
      <td>845</td>
    </tr>
    <tr>
      <th>lw_y</th>
      <td>float64</td>
      <td>198</td>
      <td>4.950</td>
      <td>785</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>float64</td>
      <td>197</td>
      <td>4.925</td>
      <td>588</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>float64</td>
      <td>197</td>
      <td>4.925</td>
      <td>510</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>float64</td>
      <td>195</td>
      <td>4.875</td>
      <td>902</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>float64</td>
      <td>187</td>
      <td>4.675</td>
      <td>895</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>float64</td>
      <td>186</td>
      <td>4.650</td>
      <td>314</td>
    </tr>
    <tr>
      <th>weight_lbs</th>
      <td>float64</td>
      <td>184</td>
      <td>4.600</td>
      <td>28</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>float64</td>
      <td>182</td>
      <td>4.550</td>
      <td>607</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>float64</td>
      <td>181</td>
      <td>4.525</td>
      <td>446</td>
    </tr>
    <tr>
      <th>height_in</th>
      <td>float64</td>
      <td>167</td>
      <td>4.175</td>
      <td>15</td>
    </tr>
    <tr>
      <th>right_handed</th>
      <td>int64</td>
      <td>0</td>
      <td>0.000</td>
      <td>2</td>
    </tr>
    <tr>
      <th>race</th>
      <td>object</td>
      <td>0</td>
      <td>0.000</td>
      <td>3</td>
    </tr>
    <tr>
      <th>time_s</th>
      <td>float64</td>
      <td>0</td>
      <td>0.000</td>
      <td>3958</td>
    </tr>
    <tr>
      <th>age</th>
      <td>int64</td>
      <td>0</td>
      <td>0.000</td>
      <td>21</td>
    </tr>
    <tr>
      <th>gender</th>
      <td>object</td>
      <td>0</td>
      <td>0.000</td>
      <td>2</td>
    </tr>
    <tr>
      <th>subj_id</th>
      <td>string[python]</td>
      <td>0</td>
      <td>0.000</td>
      <td>32</td>
    </tr>
    <tr>
      <th>activity</th>
      <td>object</td>
      <td>0</td>
      <td>0.000</td>
      <td>5</td>
    </tr>
  </tbody>
</table>

```text
activity
driving               0.250
non-study activity    0.250
walking               0.250
descending stairs     0.125
ascending stairs      0.125
Name: proportion, dtype: float64
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>time_s</th>
      <th>lw_x</th>
      <th>lw_y</th>
      <th>activity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>184</th>
      <td>2192.93</td>
      <td>-0.535</td>
      <td>0.082</td>
      <td>driving</td>
    </tr>
    <tr>
      <th>727</th>
      <td>2192.93</td>
      <td>-0.535</td>
      <td>0.082</td>
      <td>driving</td>
    </tr>
  </tbody>
</table>

```text
Разные ответы на один набор полей: 0
```

### Исправление значений
Сохраняйте исходник до преобразования. errors='coerce' превращает ошибки в NaN. Маска ниже показывает именно потерянные при преобразовании строки. Пустую цель обычно исключают из обучения и оставляют для прогноза. Перед удалением дублей выясните, может ли одинаковая покупка законно повториться. У дат проверяйте формат и часовой пояс.

Строка « 12,5 » должна стать числом 12.5. Знак вопроса числом стать не может. Сохраняем исходную строку, чтобы потом отличить ошибку преобразования от изначально пустой ячейки.

```python
# Работаем с копией представления. Только так можно показать, какие строки потерялись при преобразовании.
raw = pd.Series([" 12,5 ", "?", "—", "8", None])
# Убираем пробелы, меняем запятую на точку, нераспознанные строки превращаем в NaN.
numbers = pd.to_numeric(raw.str.strip().str.replace(",", ".", regex=False), errors="coerce")
# Выводим значения, ставшие пропусками именно при преобразовании.
display(raw[raw.notna() & numbers.isna()])
# Явно задаём порядок дня, месяца и года, исключая неоднозначность дат.
dates = pd.to_datetime(["31.12.2025", "01.01.2026"], format="%d.%m.%Y")
print(dates.dayofweek, dates.month)
# Удаляем пропущенные ответы и дубли. Копия позволяет безопасно менять столбцы.
df = df.dropna(subset=["activity"]).drop_duplicates().copy()
# Убираем пробелы по краям и приводим регистр к единому виду.
df["activity"] = df.activity.str.strip().str.lower()
```

```text
1    ?
2    —
dtype: object
```

```text
Index([2, 3], dtype='int32') Index([12, 1], dtype='int32')
```

<a name="split"></a>

<a name="s3"></a>


## 3. Сначала определите, что модель увидит впервые
* Независимые клиенты — случайный holdout. Для классификации stratify сохраняет доли, если каждый класс достаточно представлен. Для обычной регрессии уберите stratify.
* Серии одного клиента — GroupShuffleSplit и GroupKFold. При редких классах проверьте их наличие в каждом фолде, попробуйте StratifiedGroupKFold.
* Будущее — сортировка по времени, последние даты в тест, TimeSeriesSplit внутри прошлого. При перекрывающихся окнах оставляйте gap. Прогноз на дату t может использовать только известные тогда сведения.

Примеры ниже иллюстрируют разные постановки. Для датчиков выбираем группы.

Сначала делим случайно и считаем, сколько людей оказалось по обе стороны. Если число больше нуля, модель уже видела другие записи некоторых проверяемых людей.

```python
# Сначала покажем проблему случайного split, затем оставим в работе деление по участникам.
from sklearn.model_selection import train_test_split, GroupShuffleSplit, TimeSeriesSplit

# Нумеруем позиции строк независимо от пропусков в индексе после очистки.
idx = np.arange(len(df))
# Делим позиции с сохранением долей активностей для демонстрации случайного подхода.
a, b = train_test_split(idx, test_size=0.2, stratify=df.activity, random_state=42)
print(
    "При случайном делении общих людей:",
    # Пересечение множеств показывает число людей, попавших в обе части.
    len(set(df.iloc[a].subj_id) & set(df.iloc[b].subj_id)),
)
```

```text
При случайном делении общих людей: 32
```

Теперь делим по человеку. Если участник попал в тест, туда отправляются все его измерения. Проверка assert сработает, если хотя бы один человек оказался и там, и там.

```python
# split может выдавать несколько разбиений. next берёт первое, a и b получат номера строк.
a, b = next(
    # Доля теста относится к людям, все строки одного человека переходят вместе.
    GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df, groups=df.subj_id)
)
# Если a содержит 0 и 3, iloc возьмёт первую и четвёртую строки. Нумерация начинается с нуля.
X_train, X_test = df.iloc[a].copy(), df.iloc[b].copy()
# При наличии хотя бы одного общего ID проверка прервёт выполнение.
assert not set(X_train.subj_id) & set(X_test.subj_id)
```

Для прогноза на четверг можно взять среднее за понедельник, вторник и среду. Сначала shift(1) сдвигает данные на день, затем rolling(3) собирает три прошлых значения.

```python
# Для временной задачи создаём отдельный ежедневный ряд в хронологическом порядке.
series = pd.Series(range(12), index=pd.date_range("2025-01-01", periods=12))
print(pd.concat([series, series.shift(1).rolling(3).mean()], axis=1).tail())
# Проверочный отрезок всегда позже обучающего. Между ними остаётся зазор в один шаг.
for past, future in TimeSeriesSplit(3, gap=1).split(series):
    print(past, "→", future)
```

```text
0    1
2025-01-08   7  5.0
2025-01-09   8  6.0
2025-01-10   9  7.0
2025-01-11  10  8.0
2025-01-12  11  9.0
[0 1] → [3 4 5]
[0 1 2 3 4] → [6 7 8]
[0 1 2 3 4 5 6 7] → [ 9 10 11]
```

### Выбросы и новые признаки
Межквартильный размах устойчив к отдельным скачкам. За 1,5 IQR часто встречаются реальные редкие события. Если это подтверждённая ошибка, замените её на NaN. При обрезке границы оценивайте внутри каждого train. В примере только считаем подозрительные значения. Норма трёх осей меньше зависит от ориентации, но теряет направление. При пропуске компоненты не подставляем ноль.

Представь три измерения ускорения 3, 4 и 0. Длина вектора равна √(9 + 16 + 0) = 5. Если третье значение пропущено, считать его нулём нельзя. Поэтому требуем все три измерения.

```python
# Находим две границы. Ниже первой лежит примерно четверть значений, выше второй — ещё четверть.
q1, q3 = X_train.lw_x.quantile([0.25, 0.75])
# Расширяем границы квартилей на полтора межквартильных размаха.
margin = 1.5 * (q3 - q1)
print(X_train.lw_x.dropna().between(q1 - margin, q3 + margin).value_counts())
for part in [X_train, X_test]:
    # Считаем длину вектора ускорения. min_count=3 требует наличия всех трёх осей.
    part["norm"] = np.sqrt(part[["lw_x", "lw_y", "lw_z"]].pow(2).sum(axis=1, min_count=3))
display(X_train.groupby("activity").norm.describe())
```

```text
lw_x
True     2944
False      24
Name: count, dtype: int64
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
    <tr>
      <th>activity</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ascending stairs</th>
      <td>355.0</td>
      <td>1.554669</td>
      <td>0.561960</td>
      <td>0.363490</td>
      <td>1.110781</td>
      <td>1.480761</td>
      <td>1.912866</td>
      <td>3.135007</td>
    </tr>
    <tr>
      <th>descending stairs</th>
      <td>350.0</td>
      <td>1.341331</td>
      <td>0.470785</td>
      <td>0.277750</td>
      <td>0.982137</td>
      <td>1.361839</td>
      <td>1.687115</td>
      <td>2.576224</td>
    </tr>
    <tr>
      <th>driving</th>
      <td>670.0</td>
      <td>1.026270</td>
      <td>0.094021</td>
      <td>0.570240</td>
      <td>0.988889</td>
      <td>1.021307</td>
      <td>1.060400</td>
      <td>1.646550</td>
    </tr>
    <tr>
      <th>non-study activity</th>
      <td>647.0</td>
      <td>1.069151</td>
      <td>0.252416</td>
      <td>0.461611</td>
      <td>0.943493</td>
      <td>1.032407</td>
      <td>1.231149</td>
      <td>2.295464</td>
    </tr>
    <tr>
      <th>walking</th>
      <td>673.0</td>
      <td>1.193555</td>
      <td>0.288813</td>
      <td>0.334755</td>
      <td>0.979357</td>
      <td>1.191146</td>
      <td>1.420103</td>
      <td>1.950901</td>
    </tr>
  </tbody>
</table>

<a name="prep"></a>

<a name="s4"></a>


## 4. Числа и категории в одной модели
Числа заполняем медианой. При симметрии годится среднее. add_indicator сохраняет сигнал отсутствия для полей с пропусками при fit. StandardScaler вычитает среднее и делит на стандартное отклонение. RobustScaler использует медиану и IQR. MinMaxScaler переносит обучающий диапазон в [0,1], будущие значения могут выйти за него. Масштаб важен для расстояний и регуляризации.

В учебном примере используем пол для демонстрации категорий. В итоговом решении анкету исключаем. OneHotEncoder создаёт флаг на значение, handle_unknown='ignore' превращает новую категорию в нули. Для реального порядка вроде S/M/L задайте OrdinalEncoder с явным порядком. Не присваивайте произвольные ранги городам.

Для каждой строки отдельно готовим числа и категории. Например, город «Омск» можно представить столбцом «это Омск?» со значениями 1 или 0. Ниже по такому принципу обрабатывается пол участника.

```python
# Две ветки получают разные типы данных. На выходе sklearn соединяет их в одну матрицу.
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

num = ["lw_x", "lw_y", "lw_z", "norm"]
cat = ["gender"]
numeric = make_pipeline(
    # Добавляем индикаторы отсутствия и заполняем числовые пропуски медианой.
    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
)
categorical = make_pipeline(
    # Если пропущен город, подставим самый частый город из обучающих строк.
    SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
)
# Указываем, что делать с каждым типом столбцов. Пока это только план обработки.
prep = ColumnTransformer(
    # Третий элемент каждой тройки задаёт столбцы для соответствующей ветки.
    [("numbers", numeric, num), ("categories", categorical, cat)], remainder="drop"
)
# Преобразованная матрица становится входом логистической регрессии.
pipe = make_pipeline(prep, LogisticRegression(max_iter=1000))
# Сначала запоминаем, чем заменить пропуски и как закодировать категории. Затем учим модель по известным ответам.
pipe.fit(X_train[num + cat], X_train.activity)
# Проверяем новый уровень категории, который модель не встречала при обучении.
example = X_test[num + cat].head(3).copy()
# Подставляем значение, которого не было при обучении кодировщика.
example["gender"] = "unknown"
print(prep.get_feature_names_out())
print(pipe.predict(example))
order = OrdinalEncoder(
    # Фиксируем смысловой порядок размеров и выделяем код −1 для новых значений.
    categories=[["S", "M", "L"]], handle_unknown="use_encoded_value", unknown_value=-1
)
# Запоминаем порядок размеров и проверяем кодирование незнакомого XL.
print(order.fit([["S"], ["M"], ["L"]]).transform([["L"], ["XL"]]))
```

```text
['numbers__lw_x' 'numbers__lw_y' 'numbers__lw_z' 'numbers__norm'
 'numbers__missingindicator_lw_x' 'numbers__missingindicator_lw_y'
 'numbers__missingindicator_lw_z' 'numbers__missingindicator_norm'
 'categories__gender_female' 'categories__gender_male']
['driving' 'driving' 'driving']
[[ 2.]
 [-1.]]
```

<a name="s5"></a>


## 5. Что проверить перед сдачей
Передавайте в GridSearchCV весь pipe. Тогда fit_transform применяется к обучающему фолду, transform к проверочному. Раздельный get_dummies способен дать несовместимые столбцы. Если категорий тысячи, ограничьте min_frequency и оставьте разреженную матрицу. Деревьям масштабирование обычно не требуется. Для неизвестных данных сохраните имена столбцов, порядок классов и версию sklearn.

В этом примере прогнозировали все исходные метки для практики подготовки. В отчёте фильтр подъёма применяется до разбиения.
