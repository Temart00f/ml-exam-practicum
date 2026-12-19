[← Все темы](../README.md) · [Ноутбук](../Report_01.ipynb)

# Профиль активности · отчёт по модулям А, В и С

**Содержание**

- [А · 1.1. Как прочитать исходный файл](#s1)
- [1.2. Структура и назначение полей](#s2)
- [1.3–1.4. Состав выборки и разделение](#s3)
- [1.5–1.6. Итог и архив А](#s4)
- [В · 2.1–2.2. Какие датчики меняются вместе](#s5)
- [2.3. Связь с классом](#s6)
- [2.4. Поиск параметров](#s7)
- [2.5. Проверка на отложенных участниках](#s8)
- [2.6–2.7. Передача модели](#s9)
- [С · 3.1. Приложение](#s10)
- [3.2–3.3. Демонстрация и итоговая сдача](#s11)


**Задача.** Для каждой записи нового участника определить одно из четырёх состояний. Один человек может встретиться много раз. Единица прогноза — строка измерений.

[А. Данные](#data) · [В. Зависимости и модели](#model) · [С. Приложение](#app)

Запускайте сверху вниз из корня проекта. В имени отчёта 01 — пример номера рабочего места. Для повторной сборки С сначала установите зависимости из README.

<a name="data"></a>

<a name="s1"></a>


## А · 1.1. Как прочитать исходный файл
В первой строке виден разделитель `$`. У меток только один столбец, поэтому связь определяется порядком. Проверка длины обнаружит потерю строк, но перестановку без общего ключа обнаружить нельзя. Объединяем таблицы до сортировки и фильтрации. Готовый data_prep.csv оставляем резервом для самостоятельного старта В.

Создаём по папке для каждого модуля. Функция archive получает имя папки и список файлов. Например, в конце модуля А она положит две подготовленные таблицы в A/data.zip.

```python
# Создаём каталоги модулей. Данные и метки объединяем до любых фильтров, иначе потеряется соответствие.
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

for folder in ["A", "B", "C"]:
    # Разрешаем повторный запуск при уже существующих каталогах.
    Path(folder).mkdir(exist_ok=True)


# Внутри архива используем короткие имена, чтобы файлы открывались из одной папки.
def archive(folder, names):
    # Создаём архив модуля заново. Код 8 соответствует сжатию DEFLATE.
    with ZipFile(Path(folder) / "data.zip", "w", compression=8) as z:
        for name in names:
            # Записываем файл в корень архива без имени внешнего каталога.
            z.write(Path(folder) / name, name)
```

В data.csv лежат показания датчиков, в labels.csv — правильные ответы. У первой строки измерений ответ тоже в первой строке. Поэтому сначала соединяем таблицы и только потом убираем ненужные строки.

```python
# У исходной таблицы разделитель — знак доллара, у меток обычная запятая.
raw = pd.read_csv("data.csv", sep="$")
labels = pd.read_csv("labels.csv")
# Сверяем размер таблиц и требуем ровно один столбец ответов с ожидаемым именем.
assert len(raw) == len(labels) and labels.columns.tolist() == ["activity"]
# К строке измерений с номером 0 добавляем ответ с номером 0, затем так же соединяем остальные.
df = raw.join(labels)
print(df.shape, df.subj_id.nunique(), "участника")
display(df[["time_s", "lw_x", "lw_y", "activity"]].head(3), df.activity.value_counts())
```

```text
(4000, 21) 32 участника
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
      <th>0</th>
      <td>1059.33</td>
      <td>-0.941</td>
      <td>0.168</td>
      <td>driving</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2192.85</td>
      <td>-0.508</td>
      <td>0.105</td>
      <td>driving</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2187.52</td>
      <td>-0.641</td>
      <td>-0.012</td>
      <td>driving</td>
    </tr>
  </tbody>
</table>

```text
activity
driving               1000
non-study activity    1000
walking               1000
descending stairs      500
ascending stairs       500
Name: count, dtype: int64
```

<a name="s2"></a>


## 1.2. Структура и назначение полей
DataFrame хранит числа и строки в отдельных столбцах. Из описанных в исследовании 200 человек здесь представлены 32. Частота исходных приборов 100 Гц не даёт оснований считать соседние строки непрерывным сигналом. Не строим разности между соседями. Время может выдавать порядок экспериментальных заданий, демография — личность участника. Для переноса используем только 12 осей. ID нужен для разделения и ответа.

Имя lw_x читается по частям. lw обозначает левое запястье, x — направление измерения. У нас четыре датчика и по три направления у каждого, всего 12 входных чисел на одну запись.

```python
# Из позиции датчика и буквы оси строим двенадцать имён. Любое неизвестное поле обнаружит проверка словаря.
places = {
    "lw": "левое запястье",
    "lh": "левое бедро",
    "la": "левая лодыжка",
    "ra": "правая лодыжка",
}
axes = {
    # Составляем имя столбца и расшифровку с заглавной буквой оси.
    f"{p}_{a}": f"{place}, ускорение по {a.upper()}, g"
    # Перебираем коды датчиков вместе с названиями мест крепления.
    for p, place in places.items()
    # Для каждого датчика создаём три записи по направлениям измерения.
    for a in "xyz"
}
# Ключи словаря образуют упорядоченный список входов модели.
features = list(axes)
meaning = {
    "time_s": "секунды после запуска",
    # Распаковываем описания всех осей в общий словарь полей.
    **axes,
    "subj_id": "код человека",
    "gender": "пол",
    "age": "возраст, лет",
    "height_in": "рост, дюймы",
    "weight_lbs": "масса, фунты",
    "race": "группа по анкете",
    "right_handed": "1 — правша, 0 — иначе",
    "activity": "тип активности",
}
# Сравниваем множества имён, чтобы обнаружить пропущенные и лишние столбцы.
assert set(df) == set(meaning)
display(pd.DataFrame({"описание": meaning, "тип": df.dtypes, "пусто": df.isna().sum()}))
# Проверяем фактические категории анкеты по каждому полю.
for c in ["gender", "race", "right_handed"]:
    print(c, df[c].unique())
display(df.describe().T[["min", "max"]])
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>описание</th>
      <th>тип</th>
      <th>пусто</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>time_s</th>
      <td>секунды после запуска</td>
      <td>float64</td>
      <td>0</td>
    </tr>
    <tr>
      <th>lw_x</th>
      <td>левое запястье, ускорение по X, g</td>
      <td>float64</td>
      <td>217</td>
    </tr>
    <tr>
      <th>lw_y</th>
      <td>левое запястье, ускорение по Y, g</td>
      <td>float64</td>
      <td>198</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>левое запястье, ускорение по Z, g</td>
      <td>float64</td>
      <td>181</td>
    </tr>
    <tr>
      <th>lh_x</th>
      <td>левое бедро, ускорение по X, g</td>
      <td>float64</td>
      <td>226</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>левое бедро, ускорение по Y, g</td>
      <td>float64</td>
      <td>197</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>левое бедро, ускорение по Z, g</td>
      <td>float64</td>
      <td>186</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>левая лодыжка, ускорение по X, g</td>
      <td>float64</td>
      <td>195</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>левая лодыжка, ускорение по Y, g</td>
      <td>float64</td>
      <td>215</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>левая лодыжка, ускорение по Z, g</td>
      <td>float64</td>
      <td>197</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>правая лодыжка, ускорение по X, g</td>
      <td>float64</td>
      <td>187</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>правая лодыжка, ускорение по Y, g</td>
      <td>float64</td>
      <td>206</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>правая лодыжка, ускорение по Z, g</td>
      <td>float64</td>
      <td>182</td>
    </tr>
    <tr>
      <th>subj_id</th>
      <td>код человека</td>
      <td>object</td>
      <td>0</td>
    </tr>
    <tr>
      <th>gender</th>
      <td>пол</td>
      <td>object</td>
      <td>0</td>
    </tr>
    <tr>
      <th>age</th>
      <td>возраст, лет</td>
      <td>int64</td>
      <td>0</td>
    </tr>
    <tr>
      <th>height_in</th>
      <td>рост, дюймы</td>
      <td>float64</td>
      <td>167</td>
    </tr>
    <tr>
      <th>weight_lbs</th>
      <td>масса, фунты</td>
      <td>float64</td>
      <td>184</td>
    </tr>
    <tr>
      <th>race</th>
      <td>группа по анкете</td>
      <td>object</td>
      <td>0</td>
    </tr>
    <tr>
      <th>right_handed</th>
      <td>1 — правша, 0 — иначе</td>
      <td>int64</td>
      <td>0</td>
    </tr>
    <tr>
      <th>activity</th>
      <td>тип активности</td>
      <td>object</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

```text
gender ['male' 'female']
race ['caucasian' 'asian' 'black']
right_handed [1 0]
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>min</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>time_s</th>
      <td>0.590</td>
      <td>2678.550</td>
    </tr>
    <tr>
      <th>lw_x</th>
      <td>-2.082</td>
      <td>1.762</td>
    </tr>
    <tr>
      <th>lw_y</th>
      <td>-3.055</td>
      <td>1.488</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>-1.363</td>
      <td>1.137</td>
    </tr>
    <tr>
      <th>lh_x</th>
      <td>-1.016</td>
      <td>1.328</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>-3.617</td>
      <td>1.723</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>-1.313</td>
      <td>1.055</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>-5.953</td>
      <td>5.297</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>-0.945</td>
      <td>4.699</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>-1.758</td>
      <td>2.688</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>-4.855</td>
      <td>6.594</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>-1.141</td>
      <td>3.695</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>-2.211</td>
      <td>2.723</td>
    </tr>
    <tr>
      <th>age</th>
      <td>23.000</td>
      <td>54.000</td>
    </tr>
    <tr>
      <th>height_in</th>
      <td>58.000</td>
      <td>76.000</td>
    </tr>
    <tr>
      <th>weight_lbs</th>
      <td>100.000</td>
      <td>310.000</td>
    </tr>
    <tr>
      <th>right_handed</th>
      <td>0.000</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>

<a name="s3"></a>


## 1.3–1.4. Состав выборки и разделение
Сначала применяем заданное условием исключение и удаляем точные повторы вместе с меткой. В CSV спуск записан как descending stairs. Это разрешает неоднозначность перевода в PDF. Прочие действия обозначим other. Проверяем словарь перед преобразованием, чтобы опечатка не стала новым классом.

GroupShuffleSplit откладывает около 20% **людей**. Долю строк он не фиксирует. Каждый человек даёт серию похожих наблюдений, поэтому случайное деление строк может завысить качество. Фиксируем одно разбиение до подбора параметров.

По заданию нужно убрать подъём и оставить спуск. Поэтому удаляем только ascending stairs. Затем убираем полный повтор и переименовываем прочие действия в other. Из 4000 строк остаётся 3499.

```python
# Проверяем все значения до map. При опечатке map вернул бы NaN, и причина потерянной метки осталась бы скрытой.
mapping = {
    "walking": "walking",
    "descending stairs": "descending stairs",
    "driving": "driving",
    # Объединяем прочие действия под короткой меткой other.
    "non-study activity": "other",
}
# Разрешаем четыре сохраняемых значения и отдельно исключаемый подъём.
assert df.activity.isin([*mapping, "ascending stairs"]).all()
# Знак != читается «не равно». Оставляем все занятия, кроме подъёма по лестнице.
df = df.loc[df.activity != "ascending stairs"].copy()
print("Повторов:", df.duplicated().sum())
# Оставляем по одному экземпляру каждой полностью совпадающей записи.
df = df.drop_duplicates()
# Переводим исходные ответы в согласованные имена классов.
df["activity"] = df.activity.map(mapping)
# Звёздочка раскрывает список из 12 имён. reset_index заново нумерует строки после удаления лишних.
df = df[["subj_id", *features, "activity"]].reset_index(drop=True)
# Без ID нельзя гарантировать разделение по людям.
assert df.subj_id.notna().all()
```

```text
Повторов: 1
```

Если человек дал 100 измерений, все 100 должны попасть в одну часть. Иначе при проверке модель может узнать привычные движения знакомого человека. Здесь учимся на 25 людях, проверяем на семи.

```python
# Задаём одно случайное разбиение с резервом около 20% участников.
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
# В i попадут номера учебных строк, в j — проверочных. groups заставляет держать все записи одного человека вместе.
i, j = next(split.split(df, groups=df.subj_id))
# Выбираем записи по позициям и создаём независимые копии.
train, test = df.iloc[i].copy(), df.iloc[j].copy()
# Пересечение должно быть пустым. Иначе часть тестовых людей уже знакома модели.
assert set(train.subj_id).isdisjoint(test.subj_id)
print("Участники:", train.subj_id.nunique(), test.subj_id.nunique())
display(
    pd.concat(
        # Считаем число примеров каждой активности отдельно для двух частей.
        [part.activity.value_counts() for part in (train, test)],
        # Сопоставляем количества по названию активности в соседних столбцах.
        axis=1,
        # Подписываем столбцы в том же порядке, что и таблицы выше.
        keys=["train", "test"],
    )
)
# Разделяем измерения, ответы и ID для групповой проверки.
X_train, y_train, groups = train[features], train.activity, train.subj_id
# Из теста берём те же оси в том же порядке и соответствующие ответы.
X_test, y_test = test[features], test.activity
```

```text
Участники: 25 7
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>train</th>
      <th>test</th>
    </tr>
    <tr>
      <th>activity</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>driving</th>
      <td>779</td>
      <td>220</td>
    </tr>
    <tr>
      <th>walking</th>
      <td>772</td>
      <td>228</td>
    </tr>
    <tr>
      <th>other</th>
      <td>766</td>
      <td>234</td>
    </tr>
    <tr>
      <th>descending stairs</th>
      <td>408</td>
      <td>92</td>
    </tr>
  </tbody>
</table>

### Пропуски и крайние значения
Пропуски роста и веса исчезают при отборе полей. Для каждой оси вычисляем медиану по обучающей части. Она устойчива к редким ударам. Границы Тьюки служат сигналом проверки. Ускорение при движении может выходить за ±1 g, а диапазон насыщения прибора здесь не задан. Сохраняем конечные экстремумы. Категории анкеты исключены, строковые классы sklearn обрабатывает напрямую.

Представим, что по одной оси известны значения 1, 2 и 90. Медиана равна 2, среднее — 31. Для заполнения пустой ячейки берём 2, чтобы одно большое измерение не сдвинуло замену слишком далеко.

```python
# Находим две границы. Ниже первой лежит примерно четверть значений, выше второй — ещё четверть.
q1, q3 = X_train.quantile(0.25), X_train.quantile(0.75)
# Для каждой оси задаём свой отступ в полтора межквартильных размаха.
gap = 1.5 * (q3 - q1)
# Проверяем всю матрицу на бесконечности. Пропуски обработаем отдельно.
assert not np.isinf(df[features].to_numpy()).any()
display(
    pd.DataFrame(
        {
            # Считаем пропущенные измерения по каждой оси.
            "пропуски": X_train.isna().sum(),
            # Показываем, каким значением будет заменена пустота в каждом поле.
            "медиана": X_train.median(),
            # Объединяем два условия через логическое ИЛИ и считаем выходы за границы.
            "за границами": ((X_train < q1 - gap) | (X_train > q3 + gap)).sum(),
        }
    )
)
# fit вычисляет по одной медиане для каждого из 12 столбцов. Саму таблицу эта строка ещё не меняет.
fill = SimpleImputer(strategy="median").fit(X_train)


def prepare(part):
    # Сохраняем исходную таблицу с пропусками для последующей кросс-валидации.
    result = part.copy()
    # Теперь заменяем пустоты запомненными числами. Для теста используем те же числа, что и для обучения.
    result[features] = fill.transform(part[features])
    # Первое any проверяет столбцы, второе объединяет результаты в один флаг.
    assert not result.isna().any().any()
    return result


# К обеим выборкам применяем одни и те же обучающие медианы.
clean, holdout = prepare(train), prepare(test)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>пропуски</th>
      <th>медиана</th>
      <th>за границами</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>lw_x</th>
      <td>148</td>
      <td>-0.523</td>
      <td>3</td>
    </tr>
    <tr>
      <th>lw_y</th>
      <td>133</td>
      <td>-0.455</td>
      <td>0</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>116</td>
      <td>-0.137</td>
      <td>111</td>
    </tr>
    <tr>
      <th>lh_x</th>
      <td>144</td>
      <td>-0.094</td>
      <td>0</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>129</td>
      <td>-0.785</td>
      <td>310</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>136</td>
      <td>-0.387</td>
      <td>48</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>143</td>
      <td>0.105</td>
      <td>369</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>148</td>
      <td>1.008</td>
      <td>327</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>132</td>
      <td>0.094</td>
      <td>390</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>139</td>
      <td>-0.268</td>
      <td>200</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>137</td>
      <td>1.004</td>
      <td>84</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>119</td>
      <td>0.105</td>
      <td>425</td>
    </tr>
  </tbody>
</table>

<a name="s4"></a>


## 1.5–1.6. Итог и архив А
Осталось 3 499 наблюдений. В A/data.zip помещаем train.csv и test.csv с ID, двенадцатью осями и activity. Таблица ниже описывает очищенный обучающий набор. Для валидации в В берём X_train с исходными пропусками, чтобы заново оценивать медианы внутри каждого разбиения.

В train.csv попадут учебные строки, в test.csv — проверочные. У каждой есть ID человека, 12 измерений и правильный ответ. Когда будем учить модель, ID и ответ уберём из входных данных.

```python
# Сохраняем ID как поле. Служебный индекс pandas в файл не записываем.
# include=all добавляет частоты строковых значений к статистикам чисел.
display(clean.describe(include="all").T, holdout.describe(include="all").T)
for part, name in [(clean, "train"), (holdout, "test")]:
    # Записываем подготовленную часть без служебного индекса pandas.
    part.to_csv(f"A/{name}.csv", index=False)
# Включаем в первый архив только две подготовленные таблицы.
archive("A", ["train.csv", "test.csv"])
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>unique</th>
      <th>top</th>
      <th>freq</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>subj_id</th>
      <td>2725</td>
      <td>25</td>
      <td>id00b70b13</td>
      <td>128</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>lw_x</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.513248</td>
      <td>0.414845</td>
      <td>-1.68</td>
      <td>-0.887</td>
      <td>-0.523</td>
      <td>-0.172</td>
      <td>1.414</td>
    </tr>
    <tr>
      <th>lw_y</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.475993</td>
      <td>0.732554</td>
      <td>-2.844</td>
      <td>-1.121</td>
      <td>-0.455</td>
      <td>0.246</td>
      <td>1.488</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.172229</td>
      <td>0.319406</td>
      <td>-1.363</td>
      <td>-0.324</td>
      <td>-0.137</td>
      <td>0.016</td>
      <td>1.008</td>
    </tr>
    <tr>
      <th>lh_x</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.06771</td>
      <td>0.3491</td>
      <td>-1.016</td>
      <td>-0.375</td>
      <td>-0.094</td>
      <td>0.164</td>
      <td>1.035</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.844513</td>
      <td>0.406512</td>
      <td>-2.441</td>
      <td>-0.992</td>
      <td>-0.785</td>
      <td>-0.68</td>
      <td>1.723</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.361308</td>
      <td>0.193257</td>
      <td>-1.313</td>
      <td>-0.469</td>
      <td>-0.387</td>
      <td>-0.25</td>
      <td>1.055</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.009824</td>
      <td>0.912051</td>
      <td>-4.688</td>
      <td>-0.105</td>
      <td>0.105</td>
      <td>0.359</td>
      <td>5.297</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.165732</td>
      <td>0.555063</td>
      <td>-0.547</td>
      <td>0.926</td>
      <td>1.008</td>
      <td>1.32</td>
      <td>3.996</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.126708</td>
      <td>0.326323</td>
      <td>-1.758</td>
      <td>0.016</td>
      <td>0.094</td>
      <td>0.203</td>
      <td>1.992</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.183627</td>
      <td>0.903153</td>
      <td>-4.855</td>
      <td>-0.773</td>
      <td>-0.268</td>
      <td>0.055</td>
      <td>4.227</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.097492</td>
      <td>0.66991</td>
      <td>-0.832</td>
      <td>0.617</td>
      <td>1.004</td>
      <td>1.406</td>
      <td>3.414</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>2725.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.06909</td>
      <td>0.40062</td>
      <td>-2.184</td>
      <td>-0.031</td>
      <td>0.105</td>
      <td>0.211</td>
      <td>2.285</td>
    </tr>
    <tr>
      <th>activity</th>
      <td>2725</td>
      <td>4</td>
      <td>driving</td>
      <td>779</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>unique</th>
      <th>top</th>
      <th>freq</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>subj_id</th>
      <td>774</td>
      <td>7</td>
      <td>idfc5f05e4</td>
      <td>126</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>lw_x</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.521311</td>
      <td>0.40864</td>
      <td>-1.66</td>
      <td>-0.879</td>
      <td>-0.523</td>
      <td>-0.173</td>
      <td>0.852</td>
    </tr>
    <tr>
      <th>lw_y</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.446809</td>
      <td>0.714085</td>
      <td>-2.352</td>
      <td>-1.059</td>
      <td>-0.455</td>
      <td>0.253</td>
      <td>0.965</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.173789</td>
      <td>0.323931</td>
      <td>-1.234</td>
      <td>-0.309</td>
      <td>-0.137</td>
      <td>0.026</td>
      <td>0.816</td>
    </tr>
    <tr>
      <th>lh_x</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.064187</td>
      <td>0.346259</td>
      <td>-0.852</td>
      <td>-0.379</td>
      <td>-0.094</td>
      <td>0.144</td>
      <td>1.328</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.827922</td>
      <td>0.383468</td>
      <td>-2.609</td>
      <td>-0.972</td>
      <td>-0.785</td>
      <td>-0.664</td>
      <td>0.234</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.362119</td>
      <td>0.183858</td>
      <td>-1.309</td>
      <td>-0.469</td>
      <td>-0.395</td>
      <td>-0.246</td>
      <td>0.219</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.010293</td>
      <td>0.871534</td>
      <td>-3.852</td>
      <td>-0.111</td>
      <td>0.105</td>
      <td>0.331</td>
      <td>5.125</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.166437</td>
      <td>0.536993</td>
      <td>-0.223</td>
      <td>0.934</td>
      <td>1.008</td>
      <td>1.242</td>
      <td>3.129</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.131953</td>
      <td>0.322738</td>
      <td>-1.262</td>
      <td>0.02</td>
      <td>0.094</td>
      <td>0.215</td>
      <td>1.82</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>-0.235066</td>
      <td>0.83762</td>
      <td>-3.941</td>
      <td>-0.773</td>
      <td>-0.268</td>
      <td>0.03</td>
      <td>4.367</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.049134</td>
      <td>0.644234</td>
      <td>-0.594</td>
      <td>0.609</td>
      <td>1.004</td>
      <td>1.23825</td>
      <td>3.148</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>774.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.083801</td>
      <td>0.390969</td>
      <td>-2.211</td>
      <td>-0.019</td>
      <td>0.105</td>
      <td>0.206</td>
      <td>1.727</td>
    </tr>
    <tr>
      <th>activity</th>
      <td>774</td>
      <td>4</td>
      <td>other</td>
      <td>234</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>

<a name="model"></a>

<a name="s5"></a>


## В · 2.1–2.2. Какие датчики меняются вместе
Пирсон измеряет линейную связь и чувствителен к скачкам. Спирмен сравнивает ранги и улавливает монотонную кривую. Кендалл оценивает согласованность порядка пар с поправкой на совпадения. Используем одну шкалу цветов, диагональ исключаем из поиска. Коэффициенты разных методов могут отличаться по величине даже при одном направлении.

Каждая клетка карты связывает две оси. Значение около +1 означает, что они обычно растут вместе. Около −1 — что с ростом одной другая обычно уменьшается. Диагональ пропускаем, потому что там каждая ось сравнивается сама с собой.

```python
# Одинаковая шкала от −1 до 1 позволяет сравнивать знаки и величины на трёх картах.
Z = clean[features]
fig, panels = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
# Каждой области рисунка назначаем отдельный метод расчёта.
for ax, method in zip(panels, ["pearson", "spearman", "kendall"]):
    # Вычисляем коэффициенты для всех пар столбцов.
    corr = Z.corr(method=method)
    # Фиксируем пределы цветов, чтобы сравнить матрицы между собой.
    pic = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(xticks=range(12), yticks=range(12), title=method)
    # Поворачиваем имена осей, чтобы они не перекрывались.
    ax.set_xticklabels(features, rotation=90)
    ax.set_yticklabels(features)
    # Оставляем только верхний треугольник без диагонали. Каждая пара встречается один раз.
    pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    # Сравниваем силу связи без знака. Например, −0,8 сильнее, чем +0,3. В pair получим названия двух осей.
    pair = pairs.abs().idxmax()
    print(method, pair, round(pairs[pair], 3))
# Добавляем общую цветовую шкалу к трём графикам.
fig.colorbar(pic, ax=panels)
plt.show()
```

```text
pearson ('lw_x', 'lw_y') -0.547
spearman ('lw_x', 'lw_y') -0.585
```

```text
kendall
```

```text
('la_x', 'la_y') -0.396
```

![Результат 1](img/Report_01-1.png)

### Вывод по парам
У запястья X и Y растут в противоположных направлениях (−0,547 у Пирсона и −0,585 у Спирмена). Кендалл выделяет левую лодыжку X/Y (−0,396). Связь между осями ожидаема при изменении ориентации датчика. Оснований считать одну ось точной копией другой нет.

<a name="s6"></a>


## 2.3. Связь с классом
ANOVA F сравнивает разброс средних между классами с разбросом внутри них. Взаимная информация (MI) реагирует также на изменение формы распределения. Класс номинальный, присваивать ему порядок для корреляции рискованно. Сравниваем места внутри рейтингов. Наблюдения одного человека зависимы, поэтому F здесь описательная оценка. Все оси оставляем для моделей, чтобы сохранить совместные эффекты.

Проверяем, какие измерения лучше отличают одно действие от другого. Например, если при вождении запястье обычно находится в другом положении, чем при ходьбе, соответствующая ось может помочь распознать вождение.

```python
# F и MI имеют разные шкалы. Сравниваем места, а не складываем абсолютные значения.
from sklearn.feature_selection import f_classif, mutual_info_classif

scores = pd.DataFrame(
    # Из результата ANOVA берём F-статистики и рядом записываем взаимную информацию.
    {"F": f_classif(Z, y_train)[0], "MI": mutual_info_classif(Z, y_train, random_state=42)},
    index=features,
)
# Разводим показатели на два графика из-за разного масштаба.
scores.plot.bar(subplots=True, layout=(1, 2), figsize=(10, 3), legend=False)
plt.tight_layout()
plt.show()
# Если ось заняла первое место по одному способу и третье по другому, среднее место равно 2.
rank = scores.rank(ascending=False).mean(axis=1).sort_values()
display(scores.assign(mean_rank=rank).loc[rank.index])
display(Z.groupby(y_train)[rank.index[:3]].median())
```

![Результат 2](img/Report_01-2.png)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>F</th>
      <th>MI</th>
      <th>mean_rank</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>lw_y</th>
      <td>1357.357726</td>
      <td>0.535765</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>lh_x</th>
      <td>557.137076</td>
      <td>0.412945</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>ra_y</th>
      <td>252.912020</td>
      <td>0.493538</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>ra_x</th>
      <td>190.539660</td>
      <td>0.475074</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>lw_x</th>
      <td>386.056177</td>
      <td>0.336542</td>
      <td>4.5</td>
    </tr>
    <tr>
      <th>la_y</th>
      <td>126.735172</td>
      <td>0.348636</td>
      <td>5.5</td>
    </tr>
    <tr>
      <th>lh_z</th>
      <td>83.882663</td>
      <td>0.298843</td>
      <td>7.5</td>
    </tr>
    <tr>
      <th>lh_y</th>
      <td>37.671028</td>
      <td>0.310870</td>
      <td>8.5</td>
    </tr>
    <tr>
      <th>la_x</th>
      <td>67.243824</td>
      <td>0.291919</td>
      <td>8.5</td>
    </tr>
    <tr>
      <th>lw_z</th>
      <td>63.161088</td>
      <td>0.243606</td>
      <td>9.5</td>
    </tr>
    <tr>
      <th>ra_z</th>
      <td>25.326222</td>
      <td>0.234303</td>
      <td>11.0</td>
    </tr>
    <tr>
      <th>la_z</th>
      <td>9.024284</td>
      <td>0.123981</td>
      <td>12.0</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>lw_y</th>
      <th>lh_x</th>
      <th>ra_y</th>
    </tr>
    <tr>
      <th>activity</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>descending stairs</th>
      <td>-1.0200</td>
      <td>-0.006</td>
      <td>1.135</td>
    </tr>
    <tr>
      <th>driving</th>
      <td>0.2770</td>
      <td>-0.434</td>
      <td>0.609</td>
    </tr>
    <tr>
      <th>other</th>
      <td>-0.1955</td>
      <td>0.000</td>
      <td>1.023</td>
    </tr>
    <tr>
      <th>walking</th>
      <td>-1.1210</td>
      <td>0.037</td>
      <td>1.172</td>
    </tr>
  </tbody>
</table>

### Какие признаки выделяются
lw_y лидирует по обоим критериям. При вождении медиана положительная (0,277 g), при ходьбе около −1,12 g. Следом идут lh_x и ra_y. По одному lw_y трудно разделить спуск и ходьбу, их медианы близки. Это объясняет интерес к сочетаниям осей. Статистическая связь сама по себе не доказывает причинность.

<a name="s7"></a>


## 2.4. Поиск параметров
Логистическая регрессия задаёт линейный ориентир, RBF-SVM допускает изогнутые границы, случайный лес учитывает пороговые взаимодействия осей. Первым двум важен масштаб. C ослабляет регуляризацию при росте, gamma регулирует локальность SVM, глубина и размер листа ограничивают запоминание лесом.

Четыре групповых фолда дают каждому обучающему участнику один выход на валидацию. Оптимизируем macro F1, поскольку спуск встречается вдвое реже. Для ROC у SVM достаточно непрерывных оценок decision_function.

Готовим три подхода. Логистическая регрессия складывает взвешенные показания, SVM ищет границу между классами, лес объединяет решения деревьев. В grids перечислены настройки, которые будем пробовать.

```python
# Проверяем линейную границу, нелинейное ядро и ансамбль деревьев на одних участниках.
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.model_selection import ParameterGrid

SEED = 42
LR_NAME = "Logistic"
RF_NAME = "Forest"
SVM_NAME = "SVM"
METRIC_NAMES = ["F1 macro", "Accuracy"]
X_train_raw, X_test_raw = X_train, X_test
# У нас уже есть четыре понятные строковые метки. sklearn принимает их напрямую.
y_train_enc, y_test_enc = y_train, y_test
NUMERIC_VARIANTS = {"Все датчики": features}
splits = list(GroupKFold(4).split(X_train_raw, y_train_enc, groups))

def scores_activity(actual, predicted):
    """Каждое из четырёх действий одинаково важно для среднего F1."""
    return {"F1 macro": f1_score(actual, predicted, average="macro"),
            "Accuracy": accuracy_score(actual, predicted)}

grids = {
    LR_NAME: {"C": [0.1, 1, 10]},
    SVM_NAME: {"C": [1, 10], "gamma": ["scale", 0.03]},
    RF_NAME: {"max_depth": [10, None], "min_samples_leaf": [1, 4]},
}
# Для небольшой сетки заранее перечисляем все варианты, чтобы проверить каждый.
candidates = {name: list(ParameterGrid(grid)) for name, grid in grids.items()}
START_PARAMS = {name: choices[0] for name, choices in candidates.items()}


def suggest_parameters(name, trial):
    """Берём параметры текущей пробы из допустимых значений."""
    for key, values in grids[name].items():
        trial.suggest_categorical(key, values)
    return trial.params


def make_classifier(name, params):
    """Собираем одну из трёх моделей для очередной проверки."""
    if name == LR_NAME:
        return LogisticRegression(max_iter=1500, **params)
    if name == SVM_NAME:
        return SVC(random_state=SEED, **params)
    if name == RF_NAME:
        return RandomForestClassifier(n_estimators=120, random_state=SEED, **params)
    raise ValueError(name)
```

Делим 25 учебных участников на четыре группы. Каждый раз оставляем одну группу для проверки, а на других обучаем модель. Для каждого набора настроек получаем четыре оценки. Семь тестовых участников в этом выборе не участвуют.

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
Учимся: (2065, 12) (2065,) Проверяем: (660, 12) (660,)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>lw_x</th>
      <th>lw_y</th>
      <th>lw_z</th>
      <th>lh_x</th>
      <th>lh_y</th>
      <th>lh_z</th>
      <th>la_x</th>
      <th>la_y</th>
      <th>la_z</th>
      <th>ra_x</th>
      <th>ra_y</th>
      <th>ra_z</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-0.941</td>
      <td>0.168</td>
      <td>0.215</td>
      <td>-0.320</td>
      <td>-0.789</td>
      <td>-0.469</td>
      <td>0.719</td>
      <td>0.664</td>
      <td>0.176</td>
      <td>-0.809</td>
      <td>0.570</td>
      <td>0.219</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-0.578</td>
      <td>0.063</td>
      <td>-0.840</td>
      <td>-0.449</td>
      <td>-0.738</td>
      <td>-0.449</td>
      <td>0.121</td>
      <td>0.996</td>
      <td>0.023</td>
      <td>-0.840</td>
      <td>0.539</td>
      <td>0.164</td>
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
        scores.append({"Фолд": fold, **scores_activity(y_va, predicted), "Fit, с": elapsed})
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
      <th>F1 macro</th>
      <th>σ F1 macro</th>
      <th>Accuracy</th>
      <th>σ Accuracy</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Все датчики</td>
      <td>StandardScaler</td>
      <td>Logistic</td>
      <td>0.6599</td>
      <td>0.0167</td>
      <td>0.7363</td>
      <td>0.0180</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Все датчики</td>
      <td>StandardScaler</td>
      <td>Forest</td>
      <td>0.8791</td>
      <td>0.0057</td>
      <td>0.8835</td>
      <td>0.0058</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Все датчики</td>
      <td>Без изменения</td>
      <td>Logistic</td>
      <td>0.6599</td>
      <td>0.0160</td>
      <td>0.7398</td>
      <td>0.0182</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Все датчики</td>
      <td>Без изменения</td>
      <td>Forest</td>
      <td>0.8795</td>
      <td>0.0058</td>
      <td>0.8838</td>
      <td>0.0061</td>
    </tr>
  </tbody>
</table>

### Подбор настроек
Сначала проверяем заранее выбранные параметры. Для каждой следующей попытки берём тот же набор строк. Сравнение будет честным, потому что между попытками меняются только параметры. В таблице каждая строка — одна попытка, а столбец σ показывает, насколько различались оценки на отдельных частях.

```python
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Для логистической регрессии и SVM выравниваем масштаб. Лесу оставляем исходные единицы.
model_folds = {variant: prepare_variant_folds(variant, "StandardScaler")
               for variant in NUMERIC_VARIANTS}


raw_folds = {v: prepare_variant_folds(v, "Без изменения") for v in NUMERIC_VARIANTS}


def tune_pair(name, variant):
    """Подбираем параметры одной модели на одном наборе признаков."""
    folds = raw_folds[variant] if name == RF_NAME else model_folds[variant]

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
    for params in candidates[name][1:]:
        study.enqueue_trial(params)
    study.optimize(objective, n_trials=len(candidates[name]), n_jobs=1)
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
      <th>F1 macro</th>
      <th>σ F1 macro</th>
      <th>Accuracy</th>
      <th>σ Accuracy</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>9</th>
      <td>Forest</td>
      <td>Все датчики</td>
      <td>2</td>
      <td>0.8814</td>
      <td>0.0028</td>
      <td>0.8849</td>
      <td>0.0046</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Logistic</td>
      <td>Все датчики</td>
      <td>2</td>
      <td>0.6605</td>
      <td>0.0166</td>
      <td>0.7362</td>
      <td>0.0176</td>
    </tr>
    <tr>
      <th>5</th>
      <td>SVM</td>
      <td>Все датчики</td>
      <td>2</td>
      <td>0.8686</td>
      <td>0.0125</td>
      <td>0.8746</td>
      <td>0.0083</td>
    </tr>
  </tbody>
</table>

### Выбор и повторное обучение
Теперь берём лучшую конфигурацию и учим её на всех учебных строках. В `final_pipeline` сохраняем три шага. Сначала заполняем пропуски, потом выбираем столбцы и меняем масштаб, затем получаем прогноз. В приложение передаём все три шага вместе.

```python
shortlist = cv_results.sort_values(
    [METRIC_NAMES[0], METRIC_NAMES[1], "σ " + METRIC_NAMES[0]],
    ascending=[False, False, True], kind="stable"
)
winner = shortlist.iloc[0]
winner_name, winner_variant = winner[["Модель", "Набор"]]


def make_final_pipeline(row):
    """Восстанавливаем все шаги по одной строке таблицы результатов."""
    return Pipeline([
        ("base", make_base_preprocessing()),
        ("variant", make_variant_preprocessing(row["Набор"], "Без изменения" if row["Модель"] == RF_NAME else "StandardScaler")),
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
Forest Все датчики {'max_depth': None, 'min_samples_leaf': 1}
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>lw_x</th>
      <th>lw_y</th>
      <th>lw_z</th>
      <th>lh_x</th>
      <th>lh_y</th>
      <th>lh_z</th>
      <th>la_x</th>
      <th>la_y</th>
      <th>la_z</th>
      <th>ra_x</th>
      <th>ra_y</th>
      <th>ra_z</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-0.941</td>
      <td>0.168</td>
      <td>0.215</td>
      <td>-0.320</td>
      <td>-0.789</td>
      <td>-0.469</td>
      <td>0.719</td>
      <td>0.664</td>
      <td>0.176</td>
      <td>-0.809</td>
      <td>0.570</td>
      <td>0.219</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-0.641</td>
      <td>-0.012</td>
      <td>-0.840</td>
      <td>-0.355</td>
      <td>-0.777</td>
      <td>-0.449</td>
      <td>0.012</td>
      <td>1.016</td>
      <td>0.047</td>
      <td>-0.746</td>
      <td>0.719</td>
      <td>0.039</td>
    </tr>
  </tbody>
</table>

Для экзамена оставляем четыре групповые проверки и все 11 комбинаций из исходной сетки. По столбцу F1 macro выбираем победителя. Для сравнения на тесте также обучаем лучшие версии двух остальных моделей.

```python
# Для каждой модели выбираем её лучшую попытку по проверкам внутри train.
fitted = {winner_name: final_pipeline}
for name in START_PARAMS:
    if name != winner_name:
        row = shortlist.loc[shortlist["Модель"] == name].iloc[0]
        fitted[name] = make_final_pipeline(row).fit(X_train_raw, y_train_enc)

best = final_pipeline
# Перед первой проверкой на тесте сверяем порядок признаков и строк.
prepared_test = final_pipeline[:-1].transform(X_test_raw)
assert prepared_test.columns.equals(prepared_train.columns)
assert prepared_test.index.equals(y_test_enc.index)
assert np.isfinite(prepared_test.to_numpy()).all()
display(shortlist[["Модель", "Параметры", "F1 macro", "σ F1 macro"]].round(4))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Модель</th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ F1 macro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>9</th>
      <td>Forest</td>
      <td>{'max_depth': None, 'min_samples_leaf': 1}</td>
      <td>0.8814</td>
      <td>0.0028</td>
    </tr>
    <tr>
      <th>5</th>
      <td>SVM</td>
      <td>{'C': 10, 'gamma': 'scale'}</td>
      <td>0.8686</td>
      <td>0.0125</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Forest</td>
      <td>{'max_depth': None, 'min_samples_leaf': 4}</td>
      <td>0.8611</td>
      <td>0.0111</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Forest</td>
      <td>{'max_depth': 10, 'min_samples_leaf': 1}</td>
      <td>0.8591</td>
      <td>0.0134</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Forest</td>
      <td>{'max_depth': 10, 'min_samples_leaf': 4}</td>
      <td>0.8525</td>
      <td>0.0121</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SVM</td>
      <td>{'C': 1, 'gamma': 'scale'}</td>
      <td>0.8522</td>
      <td>0.0107</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SVM</td>
      <td>{'C': 10, 'gamma': 0.03}</td>
      <td>0.8471</td>
      <td>0.0092</td>
    </tr>
    <tr>
      <th>4</th>
      <td>SVM</td>
      <td>{'C': 1, 'gamma': 0.03}</td>
      <td>0.8178</td>
      <td>0.0061</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Logistic</td>
      <td>{'C': 10}</td>
      <td>0.6605</td>
      <td>0.0166</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Logistic</td>
      <td>{'C': 1}</td>
      <td>0.6599</td>
      <td>0.0167</td>
    </tr>
    <tr>
      <th>0</th>
      <td>Logistic</td>
      <td>{'C': 0.1}</td>
      <td>0.6564</td>
      <td>0.0204</td>
    </tr>
  </tbody>
</table>

<a name="s8"></a>


## 2.5. Проверка на отложенных участниках
Фиксируем выбор по CV и сравниваем все модели на тесте по условию. Повторный выбор по тесту сделал бы оценку оптимистичной. Термин weighted accuracy неоднозначен. Берём веса n/(K·nᵢ) по истинному классу каждой строки. Получаем среднюю полноту классов (balanced accuracy). При взвешивании полноты по численности получилась бы обычная accuracy. Показываем обе и два усреднения F1.

Если из 100 случаев ходьбы распознано 90, а из 10 спусков только 5, обычная точность составит 95/110, около 86%. Если оба действия одинаково важны, усредним их полноту и получим (90% + 50%)/2 = 70%. Ниже такой расчёт сделан для четырёх действий.

```python
def calculate_metrics_clf(y_true, y_pred):
    """Возвращает точность и F1 с равным и пропорциональным весом классов."""
    # Внутри редкого класса каждой строке назначается больший вес.
    weights = compute_sample_weight("balanced", y_true)
    # Вычисляем долю правильных решений с учётом этих весов.
    wa = accuracy_score(y_true, y_pred, sample_weight=weights)
    # Сверяем результат со средней полнотой классов с допуском на округление.
    assert np.isclose(wa, balanced_accuracy_score(y_true, y_pred))
    return {
        # Для обычной точности каждая запись имеет одинаковый вес.
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted accuracy": wa,
        # Усредняем F1 четырёх классов поровну.
        "macro F1": f1_score(y_true, y_pred, average="macro"),
        # Вклад класса в F1 пропорционален числу его тестовых строк.
        "weighted F1": f1_score(y_true, y_pred, average="weighted"),
    }


# Находим самый частый класс train для базового прогноза.
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
rows = {}
# Добавляем к обученным моделям константный ориентир.
for name, estimator in {"constant": baseline, **fitted}.items():
    # Считаем одинаковый набор метрик на одних и тех же людях.
    rows[name] = calculate_metrics_clf(y_test, estimator.predict(X_test))
display(pd.DataFrame(rows).T)

# Даём модели только вопросы из теста. Её ответы записываем в pred, чтобы сравнить с y_test.
pred = best.predict(X_test)
print(classification_report(y_test, pred, digits=3))
# Строим матрицу по истинным и предсказанным классам.
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, xticks_rotation=30, cmap="Blues", colorbar=False
)
plt.show()
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>accuracy</th>
      <th>weighted accuracy</th>
      <th>macro F1</th>
      <th>weighted F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>constant</th>
      <td>0.284238</td>
      <td>0.250000</td>
      <td>0.110664</td>
      <td>0.125820</td>
    </tr>
    <tr>
      <th>Forest</th>
      <td>0.900517</td>
      <td>0.897361</td>
      <td>0.899556</td>
      <td>0.900194</td>
    </tr>
    <tr>
      <th>Logistic</th>
      <td>0.749354</td>
      <td>0.665725</td>
      <td>0.661641</td>
      <td>0.731424</td>
    </tr>
    <tr>
      <th>SVM</th>
      <td>0.904393</td>
      <td>0.898788</td>
      <td>0.900189</td>
      <td>0.903838</td>
    </tr>
  </tbody>
</table>

```text
precision    recall  f1-score   support

descending stairs      0.909     0.870     0.889        92
          driving      0.982     0.991     0.986       220
            other      0.921     0.799     0.856       234
          walking      0.812     0.930     0.867       228

         accuracy                          0.901       774
        macro avg      0.906     0.897     0.900       774
     weighted avg      0.905     0.901     0.900       774
```

![Результат 3](img/Report_01-3.png)

### ROC по схеме «один против остальных»
Для каждого класса меняем порог оценки. По горизонтали доля ложных срабатываний среди остальных, по вертикали полнота. Берём непрерывный балл SVM или вероятность в порядке classes_. AUC оценивает ранжирование, ошибки при окончательном выборе класса видны в матрице выше.

Для линии «вождение» временно считаем все остальные занятия одним классом. Снижаем порог уверенности модели. Она замечает больше случаев вождения, но может и чаще принимать за него другие движения. Каждая точка кривой соответствует одному порогу.

```python
# Столбец k соответствует classes_[k]. Для текущего класса временно превращаем метки в True и False.
values = (
    # Для вероятностной модели берём все столбцы вероятностей.
    best.predict_proba(X_test)
    # Проверяем, доступен ли у выбранной цепочки метод predict_proba.
    if hasattr(best, "predict_proba")
    # Для SVM без вероятностей используем непрерывные оценки решения.
    else best.decision_function(X_test)
)
# Сопоставляем номер столбца с именем класса из обученной модели.
for k, label in enumerate(best.classes_):
    # Сравнение с label даёт True для нужного действия. Для разных порогов считаем доли ложных и верных срабатываний.
    fp, tp, _ = roc_curve(y_test == label, values[:, k])
    # Добавляем на график кривую и площадь под ней для текущего класса.
    plt.plot(fp, tp, label=f"{label} · {auc(fp,tp):.3f}")
# Диагональ показывает ориентир случайного ранжирования.
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend()
plt.show()
```

![Результат 4](img/Report_01-4.png)

### Интерпретация
На 774 строках семи новых людей SVM имеет лучший тестовый macro F1 (0,9002), лес почти равен ему (0,8996). На четырёх фолдах лес набрал 0,8814 против 0,8686 у SVM. Для приложения оставляем лидера CV. По семи людям нельзя уверенно заключить, что разница устойчива.

У леса полнота вождения 99,1%, прочей активности 79,9%. Из 234 прочих записей пропущено 47. У ходьбы высокая полнота при точности 81,2%, то есть модель часто относит к ходьбе другие движения. AUC вождения составляет 0,9998, спуска 0,9939, прочей активности 0,9675 и ходьбы 0,9647. Кривые выше диагонали показывают способность ранжировать даже при таких ошибках. Для следующей проверки полезно отдельно исследовать неоднородный класс other.

<a name="s9"></a>


## 2.6–2.7. Передача модели
B/data.zip содержит те же подготовленные таблицы и model.joblib. Второй файл svm.joblib сохраняет лидера по тестовой таблице. В бинарном файле храним всю цепочку, включая заполнение пропусков. Загружаем только собственный доверенный файл в совместимом окружении. Для демонстрации берём по одной записи каждого класса из теста, исключаем ответы.

Записываем модели на диск и сразу проверяем чтение. Если загруженная модель получила те же измерения, она должна вернуть те же ответы в том же порядке.

```python
# Обе модели сохраняем вместе с их преобразованиями. Перед передачей сверяем прогноз загруженного леса.
joblib.dump(fitted["SVM"], "B/svm.joblib", compress=3)
# Сжимаем всю цепочку победителя CV, включая подготовку данных.
joblib.dump(best, "B/model.joblib", compress=3)
# Сопоставляем ответы построчно, чтобы обнаружить даже перестановку.
assert np.array_equal(joblib.load("B/model.joblib").predict(X_test), pred)
for name in ["train.csv", "test.csv"]:
    # Копируем готовые CSV побайтно без повторного округления чисел.
    Path("B", name).write_bytes(Path("A", name).read_bytes())
# Упаковываем обе таблицы и обе обученные модели.
archive("B", ["train.csv", "test.csv", "model.joblib", "svm.joblib"])
# Берём по примеру каждого класса, убирая правильные ответы из входного файла.
test.groupby("activity").head(1).drop(columns="activity").to_csv("C/example.csv", index=False)
```

<a name="app"></a>

<a name="s10"></a>


## С · 3.1. Приложение
Запуск из корня проекта в отдельном терминале — `python C/app.py`. Открываем http://127.0.0.1:5050, выбираем «Прогноз», загружаем C/example.csv и скачиваем prediction.csv. Для файла из архива запустите app.py рядом с model.joblib.

Flask связывает адрес с функцией page. GET показывает форму, POST читает файл в память. В predict_csv порядок столбцов берём из feature_names_in_. Пропуск отдельной оси обрабатывает Pipeline. Строку без всех измерений отклоняем. ID читаем строкой для сохранения ведущих нулей. HTML выводит первые восемь ответов, ссылка содержит весь CSV. Полный код с разбором приведён в [05 · Приложение](05_App.md).

Копируем модель в папку приложения. На четырёх снимках видно, что увидит пользователь от открытия страницы до получения результата.

```python
# Приложение ищет модель рядом с app.py. Копируем именно победителя групповой проверки.
from IPython.display import Image
from shutil import copyfile

# Помещаем модель в каталог, из которого её загружает приложение.
copyfile("B/model.joblib", "C/model.joblib")
for number in range(1, 5):
    display(Image(filename=f"C/{number}.png", width=800))
```

![Результат 5](img/Report_01-5.png)

![Результат 6](img/Report_01-6.png)

![Результат 7](img/Report_01-7.png)

![Результат 8](img/Report_01-8.png)

### Проверяем результат и обработку ошибки
В архиве есть результат реального скачивания для примера. Сравним с моделью по всем строкам, включая порядок. Проверим, что неполный набор столбцов вызывает понятную ошибку.

Проверяем два случая. С правильным файлом ответы в скачанном CSV должны совпасть с прямым прогнозом модели. Если есть один ID без измерений, приложение должно сообщить об ошибке.

```python
# Сравниваем результат браузера с вызовом модели и имитируем ошибочный файл в памяти.
from io import BytesIO
from runpy import run_path

# Получаем словарь объектов скрипта без запуска слушающего сервера.
service = run_path("C/app.py")
# Создаём клиент, который отправляет запросы прямо в приложение.
client = service["app"].test_client()
sample = pd.read_csv("C/example.csv")
downloaded = pd.read_csv("C/prediction.csv")
# Проверяем точные имена и порядок двух требуемых полей.
assert list(downloaded) == ["subj_id", "predict"]
# Сверяем последовательность ID до и после прогноза.
assert downloaded.subj_id.equals(sample.subj_id)
# Сопоставляем ответы построчно, чтобы обнаружить даже перестановку.
assert np.array_equal(downloaded.predict, best.predict(sample[features]))
# Имитируем загрузку CSV без обязательных измерений.
response = client.post("/predict", data={"file": (BytesIO(b"subj_id\n1\n"), "bad.csv")})
# Мы специально загрузили неправильный файл. Ответ 400 означает, что приложение заметило ошибку.
assert response.status_code == 400
display(downloaded)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>subj_id</th>
      <th>predict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>idfc5f05e4</td>
      <td>driving</td>
    </tr>
    <tr>
      <th>1</th>
      <td>idc91a49d0</td>
      <td>other</td>
    </tr>
    <tr>
      <th>2</th>
      <td>id86237981</td>
      <td>other</td>
    </tr>
    <tr>
      <th>3</th>
      <td>id4ea159a8</td>
      <td>descending stairs</td>
    </tr>
  </tbody>
</table>

<a name="s11"></a>


## 3.2–3.3. Демонстрация и итоговая сдача
Четыре снимка из браузера показывают приветствие, форму, выбранный файл и содержимое полученного CSV. При изменении приложения обновите 1.png–4.png в C. Добавляем каждый снимок целиком на слайд 16∶9.

В C/data.zip войдут исходник, модель, зависимости, входной пример, скачанное заключение и презентация. Сервис возвращает одну метку на запись. Категории «подъём» у него нет, поэтому вход должен соответствовать четырём изученным классам.

На каждый слайд помещаем один снимок. Затем открываем презентацию заново, пересчитываем слайды и проверяем, что из каждого архива можно прочитать все файлы.

```python
# Размер слайда соответствует снимкам. После записи открываем презентацию заново и проверяем все архивы.
from pptx import Presentation
from pptx.util import Inches

deck = Presentation()
# Задаём пропорции 16 к 9 в дюймах, как у снимков экрана.
deck.slide_width, deck.slide_height = Inches(13 + 1 / 3), Inches(7.5)
for number in range(1, 5):
    # Выбираем пустой макет стандартного шаблона без заголовков.
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    # Размещаем снимок от левого верхнего угла на всю площадь слайда.
    slide.shapes.add_picture(f"C/{number}.png", 0, 0, deck.slide_width, deck.slide_height)
deck.save("C/demo.pptx")
# Повторно открываем файл и сверяем число слайдов с условием.
assert len(Presentation("C/demo.pptx").slides) == 4
archive(
    "C",
    [
        "app.py",
        "model.joblib",
        "requirements.txt",
        "example.csv",
        "prediction.csv",
        "demo.pptx",
    ],
)
for module in "ABC":
    # Открываем каждый готовый архив в режиме чтения.
    with ZipFile(f"{module}/data.zip") as z:
        # testzip возвращает None, если все записи прошли проверку целостности.
        assert z.testzip() is None
        print(module, z.namelist())
```

```text
A ['train.csv', 'test.csv']
B ['train.csv', 'test.csv', 'model.joblib', 'svm.joblib']
C ['app.py', 'model.joblib', 'requirements.txt', 'example.csv', 'prediction.csv', 'demo.pptx']
```
