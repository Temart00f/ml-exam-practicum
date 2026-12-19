[← Все темы](../README.md) · [Ноутбук](../00_Start.ipynb)

# Быстрый старт на экзамене

**Содержание**

- [1. Рабочий шаблон для двух типов задач](#s1)
- [2. Подготовка](#s2)
- [3. Три модели одной командой](#s3)
- [4. Контроль](#s4)
- [5. Выгрузка и контрольное чтение](#s5)
- [Регрессия · готовый второй проход](#s6)
- [2. Подготовка](#s7)
- [3. Три модели одной командой](#s8)
- [4. Контроль](#s9)
- [5. Выгрузка и контрольное чтение](#s10)
- [Если появилась ошибка](#s11)


## Как читать код, если ты только начинаешь

Представь, что нужно угадать цену квартиры по её площади и числу комнат.

| Площадь | Комнат | Цена |
|---:|---:|---:|
| 40 | 1 | 3 000 000 |
| 65 | 2 | 4 800 000 |
| 52 | 2 | 3 900 000 |

**X** — то, что известно до прогноза. Здесь это первые два столбца. **y** — ответ, который хотим получить. Здесь это цена. Если дать модели цену среди входных данных, она сможет просто подсмотреть ответ.

Для примера оставим последнюю квартиру для проверки. Тогда `X_train` — площади и комнаты первых двух квартир, `y_train` — их цены. В `X_test` передаём только 52 и 2. Правильную цену 3 900 000 храним отдельно в `y_test`.

- `model.fit(X_train, y_train)` — показываем модели примеры вместе с правильными ответами.
- `pred = model.predict(X_test)` — просим назвать цену последней квартиры. Допустим, получили 4 100 000.
- `abs(3_900_000 - 4_100_000)` — узнаём, на сколько ошиблись. Здесь на 200 000 рублей.

Три строки нужны, чтобы понять обозначения. Ниже разберём два полноценных примера. Если в условии спрашивают **«какой вид?»**, начни с цветов. Если спрашивают **«сколько?»**, переходи к [регрессии](#s6).

**За первую минуту** определите, что означает одна строка, какой столбец предсказываем, какие поля доступны в момент прогноза и что считается ошибкой. Выпишите требуемые файлы. Сразу назовите отчёт по номеру места. После каждого пункта оставляйте вывод с числом и объяснением принятого решения.

| Что встретилось | Где искать |
|---|---|
| CSV, объединение, выбросы, группы, время, категории | [01 · Данные](01_Data.md) |
| Нужны три зависимости между входами и две с целью | [02 · Анализ](02_EDA.md) |
| Нужно предсказать класс, выбрать порог, построить ROC | [03 · Классификация](03_Classification.md) |
| Нужно предсказать число, объяснить ошибку | [04 · Регрессия](04_Regression.md) |
| Дашборд, выгрузка, архив, скриншоты | [Разбор прошлого экзамена](Report_01.md) и [05 · Приложение](05_App.md) |
| Сравнить заполнение, выбросы, кодирование | [06 · Варианты предобработки](06_Preprocessing.md) |
| Редкий класс, Optuna и цена ошибок | [07 · Эксперименты](07_Models.md) |
| Время, события, текст, кластеры, изображения и ранжирование | [08 · Сценарии](08_Scenarios.md) |
| Много нулей, квантили и время до события | [09 · Особые задачи](09_Regression_Cases.md) |

<a name="s1"></a>


## 1. Рабочий шаблон для двух типов задач
Сначала показана классификация, ниже есть второй готовый проход для регрессии. Для своего файла замените блок генерации на pd.read_csv, задайте target и исключите ID, будущие признаки и производные ответа. Здесь строки независимы. Для повторов участников используйте схему из отчёта. Все примеры работают без скачивания датасетов.

Представь таблицу с цветами. В каждой строке четыре измерения и название вида. Мы закрываем название и учим модель угадывать его по измерениям. Ниже вместо названий стоят коды 0, 1 и 2. Задача всё равно про выбор вида цветка.

```python
# Определяем тип задачи по смыслу ответа. Числовые коды классов тоже требуют классификатора.
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

task = "classification"
# Если в task опечатка, лучше сразу остановиться, чем случайно решить другую задачу.
assert task in ["classification", "regression"]
# Получится True для выбора класса и False для прогноза числа.
classification = task == "classification"
# Берём цветы для классификации или таблицу с числовым ответом для регрессии. В обоих случаях ответ лежит в столбце target.
df = load_iris(as_frame=True).frame if classification else load_diabetes(as_frame=True).frame
target = "target"
# Убираем строки без ответа и полные повторы до разделения выборки.
df = df.dropna(subset=[target]).drop_duplicates()
# Слева в X_train кладём всё, кроме ответа. Справа в y_train кладём только ответы в том же порядке.
X_train, y_train = df.drop(columns=target), df[target]
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    X_train,
    y_train,
    # Откладываем пятую часть строк для итоговой проверки.
    test_size=0.2,
    # Число 42 можно заменить. Если оно одинаковое при повторных запусках, строки разделятся одинаково.
    random_state=42,
    # Если один вид составляет треть всех цветов, стараемся сохранить эту треть и в тесте. Для прогноза числа ставим None.
    stratify=y_train if classification else None,
)
print(X_train.shape, X_test.shape)
display(X_train.head(2))
```

```text
(119, 4) (30, 4)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>sepal length (cm)</th>
      <th>sepal width (cm)</th>
      <th>petal length (cm)</th>
      <th>petal width (cm)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>6</th>
      <td>4.6</td>
      <td>3.4</td>
      <td>1.4</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>128</th>
      <td>6.4</td>
      <td>2.8</td>
      <td>5.6</td>
      <td>2.1</td>
    </tr>
  </tbody>
</table>

<a name="s2"></a>


## 2. Подготовка
Проверьте типы вручную. Числовой код района часто лучше перевести в строку. Уберите или разложите даты. Встроенные наборы числовые, ветка категорий подключится автоматически, когда такие поля появятся.

Посмотри на два списка в конце ячейки. Первый содержит числовые поля, второй — остальные. В примере все четыре измерения числовые, поэтому второй список пуст. Если добавить столбец «цвет», он попадёт во вторую ветку.

```python
# select_dtypes выбирает числовые столбцы, columns берёт их имена, tolist собирает имена в список.
numbers = X_train.select_dtypes(include="number").columns.tolist()
# Из всех названий вычёркиваем уже выбранные числовые. Остаются, например, город и цвет.
categories = X_train.columns.difference(numbers).tolist()
# Указываем, что делать с каждым типом столбцов. Пока это только план обработки.
prep = ColumnTransformer(
    [
        # Числа заполняем медианой своего столбца и приводим к общей шкале.
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        (
            "cat",
            make_pipeline(
                # Если пропущен город, подставим самый частый город из обучающих строк.
                SimpleImputer(strategy="most_frequent"),
                # Если в тесте встретится новый город, программа продолжит работу и поставит 0 во всех известных городах.
                OneHotEncoder(handle_unknown="ignore"),
            ),
            categories,
        ),
    ]
)
print(numbers, categories)
```

```text
['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'] []
```

<a name="s3"></a>


## 3. Три модели одной командой
В списке сеток каждая модель получает собственные параметры. Первый кандидат — линейный ориентир, второй объясним порогами, третий усредняет деревья. При большом числе комбинаций используйте RandomizedSearchCV с n_iter и random_state. Не запускайте одновременно все ядра на двух уровнях. Для сдачи лучше иметь полностью выполненную небольшую сетку.

Как выбрать модель, если правильные ответы теста пока трогать нельзя? Делим 119 учебных строк на четыре части. Три части показываем модели с ответами, на четвёртой проверяем её прогнозы. Повторяем четыре раза, каждый раз меняя проверочную часть. Одна такая часть называется фолдом.

```python
# Сравним три семейства на одних разбиениях. У каждого кандидата своя сетка допустимых параметров.
if classification:
    # Увеличиваем предел числа итераций для сходимости оптимизатора.
    linear = LogisticRegression(max_iter=2000)
    # Дерево учится разделять классы порогами признаков.
    tree = DecisionTreeClassifier(random_state=42)
    # Лес усредняет оценки нескольких деревьев, уменьшая зависимость от одного разбиения.
    forest = RandomForestClassifier(random_state=42, n_estimators=80)
    # model — имя шага, C — настройка модели. Два подчёркивания соединяют эти имена.
    strength = "model__C"
    # Каждый из четырёх фолдов сохраняет примерно те же пропорции классов.
    cv = StratifiedKFold(4, shuffle=True, random_state=42)
    # Считаем F1 каждого вида отдельно, складываем и делим на число видов. Редкий вид так же важен, как частый.
    scoring = "f1_macro"
else:
    # Ridge сжимает большие коэффициенты квадратичным штрафом.
    linear = Ridge()
    # В каждом листе регрессор по умолчанию выдаёт среднее значение цели.
    tree = DecisionTreeRegressor(random_state=42)
    # Регрессионный лес усредняет числовые прогнозы деревьев.
    forest = RandomForestRegressor(random_state=42, n_estimators=80)
    # Так поиск поймёт, что нужно менять параметр alpha у модели внутри шага model.
    strength = "model__alpha"
    # Перемешиваем независимые наблюдения перед делением на четыре части.
    cv = KFold(4, shuffle=True, random_state=42)
    # Поиск выбирает максимум. Поэтому перед ошибкой ставят минус, чтобы −10 оказалось лучше −20.
    scoring = "neg_mean_absolute_error"

# Связываем подготовку и обучение. На каждом фолде они будут выполняться вместе.
pipeline = Pipeline([("prep", prep), ("model", linear)])
# Каждый словарь ниже отвечает за одну модель. В квадратных скобках перечислены значения, которые надо попробовать.
grid = [
    # Ключ strength подставляет C или alpha в зависимости от задачи.
    {"model": [linear], strength: [0.1, 1, 10]},
    # Сравниваем деревья с ограничениями глубины в три и шесть уровней.
    {"model": [tree], "model__max_depth": [3, 6]},
    # Задаём минимальное число обучающих строк в конечном листе.
    {"model": [forest], "model__min_samples_leaf": [1, 4]},
]
# Создаём объект поиска. Сам перебор начнётся только при вызове fit.
search = GridSearchCV(
    # Сохраняем оценки на обучении для сравнения с валидацией.
    pipeline, grid, cv=cv, scoring=scoring, return_train_score=True, error_score="raise"
)
# Пробуем настройки на учебных строках. Лучший вариант автоматически обучается ещё раз на всей учебной части.
search.fit(X_train, y_train)
# В таблице test означает валидационный фолд, rank=1 соответствует лучшему среднему.
cols = ["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
display(pd.DataFrame(search.cv_results_)[cols].sort_values("rank_test_score"))
print("Лучшие параметры", search.best_params_)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>params</th>
      <th>mean_train_score</th>
      <th>mean_test_score</th>
      <th>std_test_score</th>
      <th>rank_test_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>{'model': LogisticRegression(max_iter=2000), '...</td>
      <td>0.960456</td>
      <td>0.964110</td>
      <td>0.044989</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'model': LogisticRegression(max_iter=2000), '...</td>
      <td>0.980267</td>
      <td>0.947275</td>
      <td>0.040815</td>
      <td>2</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'model': RandomForestClassifier(n_estimators=...</td>
      <td>1.000000</td>
      <td>0.928758</td>
      <td>0.047972</td>
      <td>3</td>
    </tr>
    <tr>
      <th>6</th>
      <td>{'model': RandomForestClassifier(n_estimators=...</td>
      <td>0.980267</td>
      <td>0.928758</td>
      <td>0.047972</td>
      <td>3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'model': DecisionTreeClassifier(random_state=...</td>
      <td>0.983094</td>
      <td>0.928372</td>
      <td>0.058734</td>
      <td>5</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'model': DecisionTreeClassifier(random_state=...</td>
      <td>1.000000</td>
      <td>0.920277</td>
      <td>0.043307</td>
      <td>6</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'model': LogisticRegression(max_iter=2000), '...</td>
      <td>0.924048</td>
      <td>0.913878</td>
      <td>0.059346</td>
      <td>7</td>
    </tr>
  </tbody>
</table>

```text
Лучшие параметры {'model': LogisticRegression(max_iter=2000), 'model__C': 1}
```

<a name="s4"></a>


## 4. Контроль
mean_test_score в таблице выше относится к фолдам внутри train. Отложенная выборка появляется ниже. Большой разрыв train и CV подсказывает проверить переобучение. При отрицательной MAE значение −40 лучше −60. Для отчёта выводите ошибку с положительным знаком.

Прочитай строку класса 1. В столбце support стоит 10, то есть в тесте десять цветов этого вида. Recall 0,90 означает, что модель узнала девять из них. Precision 0,90 означает, что из десяти цветов, которым модель присвоила код 1, девять действительно относятся к этому виду.

```python
# Только теперь открываем тест. Передаём сырые признаки, поскольку подготовка уже входит в best.
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Забираем готовую модель вместе с правилами заполнения пропусков и обработки столбцов.
best = search.best_estimator_
# Даём модели только вопросы из теста. Её ответы записываем в pred, чтобы сравнить с y_test.
pred = best.predict(X_test)
if classification:
    print(classification_report(y_test, pred, zero_division=0))
else:
    print(
        "MAE",
        # Усредняем модули отклонений, чтобы ошибки разных знаков не компенсировались.
        mean_absolute_error(y_test, pred),
        "RMSE",
        # Корень возвращает среднюю квадратичную ошибку в единицы цели.
        np.sqrt(mean_squared_error(y_test, pred)),
        "R²",
        # Сравниваем остаточный разброс с разбросом цели вокруг её среднего.
        r2_score(y_test, pred),
    )
```

```text
precision    recall  f1-score   support

           0       1.00      1.00      1.00        10
           1       0.90      0.90      0.90        10
           2       0.90      0.90      0.90        10

    accuracy                           0.93        30
   macro avg       0.93      0.93      0.93        30
weighted avg       0.93      0.93      0.93        30
```

<a name="s5"></a>


## 5. Выгрузка и контрольное чтение
Для демонстрации пишем во временную папку, которая очищается при выходе из with. Чтобы оставить результат, замените путь root на Path('result') и создайте её через mkdir(exist_ok=True). Вместо индекса используйте реальный ID из исходного файла в порядке X_test. Не сортируйте его отдельно.

Представь, что завтра надо предсказать вид ещё одного цветка. В model.joblib лежат обученная модель и правила подготовки данных. В prediction.csv лежат уже полученные ответы. Значение None после списка файлов означает, что при проверке архива ошибок чтения не нашлось.

```python
# После записи повторяем прогноз. Так можно обнаружить сохранение только последнего шага Pipeline.
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import joblib

# После выхода из блока Python удалит временную папку вместе с содержимым.
with TemporaryDirectory() as folder:
    root = Path(folder)
    # Записываем всю цепочку, включая обученные преобразования.
    joblib.dump(best, root / "model.joblib")
    # Загружаем созданный нами файл для контрольного прогноза.
    restored = joblib.load(root / "model.joblib")
    # Если после загрузки изменился хотя бы один ответ, Python остановится на этой строке.
    assert np.array_equal(restored.predict(X_test), pred)
    # Связываем прогнозы с исходными индексами в текущем порядке теста.
    output = pd.DataFrame({"row_id": X_test.index, "predict": pred})
    # Отключаем запись дополнительного столбца индекса.
    output.to_csv(root / "prediction.csv", index=False)
    # Режим w создаёт архив заново, ZIP_DEFLATED включает сжатие.
    with ZipFile(root / "data.zip", "w", ZIP_DEFLATED) as z:
        for name in ["model.joblib", "prediction.csv"]:
            # Второй аргумент задаёт имя внутри архива без локального пути.
            z.write(root / name, name)
    # Открываем готовый архив для проверки списка файлов и контрольных сумм.
    with ZipFile(root / "data.zip") as z:
        print(z.namelist(), z.testzip())
    display(output.head())
```

```text
['model.joblib', 'prediction.csv'] None
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>row_id</th>
      <th>predict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>69</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>66</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>141</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>7</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>147</td>
      <td>2</td>
    </tr>
  </tbody>
</table>

<a name="s6"></a>


## Регрессия · готовый второй проход
Тот же шаблон с числовой целью. Ниже видны параметры и ошибки на встроенном наборе diabetes.

Теперь вопрос звучит «каким будет значение показателя?». Модель может ответить 137,5. Это регрессия. В выводе (353, 10) означает 353 строки для обучения и 10 входных полей. Ещё 89 строк отложены для итоговой проверки.

```python
# Определяем тип задачи по смыслу ответа. Числовые коды классов тоже требуют классификатора.
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

task = "regression"
# Если в task опечатка, лучше сразу остановиться, чем случайно решить другую задачу.
assert task in ["classification", "regression"]
# Получится True для выбора класса и False для прогноза числа.
classification = task == "classification"
# Берём цветы для классификации или таблицу с числовым ответом для регрессии. В обоих случаях ответ лежит в столбце target.
df = load_iris(as_frame=True).frame if classification else load_diabetes(as_frame=True).frame
target = "target"
# Убираем строки без ответа и полные повторы до разделения выборки.
df = df.dropna(subset=[target]).drop_duplicates()
# Слева в X_train кладём всё, кроме ответа. Справа в y_train кладём только ответы в том же порядке.
X_train, y_train = df.drop(columns=target), df[target]
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    X_train,
    y_train,
    # Откладываем пятую часть строк для итоговой проверки.
    test_size=0.2,
    # Число 42 можно заменить. Если оно одинаковое при повторных запусках, строки разделятся одинаково.
    random_state=42,
    # Если один вид составляет треть всех цветов, стараемся сохранить эту треть и в тесте. Для прогноза числа ставим None.
    stratify=y_train if classification else None,
)
print(X_train.shape, X_test.shape)
display(X_train.head(2))
```

```text
(353, 10) (89, 10)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>sex</th>
      <th>bmi</th>
      <th>bp</th>
      <th>s1</th>
      <th>s2</th>
      <th>s3</th>
      <th>s4</th>
      <th>s5</th>
      <th>s6</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>17</th>
      <td>0.070769</td>
      <td>0.05068</td>
      <td>0.012117</td>
      <td>0.056301</td>
      <td>0.034206</td>
      <td>0.049416</td>
      <td>-0.039719</td>
      <td>0.034309</td>
      <td>0.027364</td>
      <td>-0.001078</td>
    </tr>
    <tr>
      <th>66</th>
      <td>-0.009147</td>
      <td>0.05068</td>
      <td>-0.018062</td>
      <td>-0.033213</td>
      <td>-0.020832</td>
      <td>0.012152</td>
      <td>-0.072854</td>
      <td>0.071210</td>
      <td>0.000272</td>
      <td>0.019633</td>
    </tr>
  </tbody>
</table>

<a name="s7"></a>


## 2. Подготовка
Проверьте типы вручную. Числовой код района часто лучше перевести в строку. Уберите или разложите даты. Встроенные наборы числовые, ветка категорий подключится автоматически, когда такие поля появятся.

Например, возраст измеряется в годах, а давление — в других единицах. Чтобы крупные числа не влияли на обучение только из-за единиц измерения, из каждого значения вычитаем среднее его столбца и делим на стандартное отклонение.

```python
# select_dtypes выбирает числовые столбцы, columns берёт их имена, tolist собирает имена в список.
numbers = X_train.select_dtypes(include="number").columns.tolist()
# Из всех названий вычёркиваем уже выбранные числовые. Остаются, например, город и цвет.
categories = X_train.columns.difference(numbers).tolist()
# Указываем, что делать с каждым типом столбцов. Пока это только план обработки.
prep = ColumnTransformer(
    [
        # Числа заполняем медианой своего столбца и приводим к общей шкале.
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        (
            "cat",
            make_pipeline(
                # Если пропущен город, подставим самый частый город из обучающих строк.
                SimpleImputer(strategy="most_frequent"),
                # Если в тесте встретится новый город, программа продолжит работу и поставит 0 во всех известных городах.
                OneHotEncoder(handle_unknown="ignore"),
            ),
            categories,
        ),
    ]
)
print(numbers, categories)
```

```text
['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6'] []
```

<a name="s8"></a>


## 3. Три модели одной командой
В списке сеток каждая модель получает собственные параметры. Первый кандидат — линейный ориентир, второй объясним порогами, третий усредняет деревья. При большом числе комбинаций используйте RandomizedSearchCV с n_iter и random_state. Не запускайте одновременно все ядра на двух уровнях. Для сдачи лучше иметь полностью выполненную небольшую сетку.

Здесь побеждает модель с меньшей ошибкой. В таблице поиска у ошибки стоит минус, потому что sklearn выбирает самое большое значение. Из −43 и −60 выиграет −43. В обычных единицах это ошибка 43.

```python
# Сравним три семейства на одних разбиениях. У каждого кандидата своя сетка допустимых параметров.
if classification:
    # Увеличиваем предел числа итераций для сходимости оптимизатора.
    linear = LogisticRegression(max_iter=2000)
    # Дерево учится разделять классы порогами признаков.
    tree = DecisionTreeClassifier(random_state=42)
    # Лес усредняет оценки нескольких деревьев, уменьшая зависимость от одного разбиения.
    forest = RandomForestClassifier(random_state=42, n_estimators=80)
    # model — имя шага, C — настройка модели. Два подчёркивания соединяют эти имена.
    strength = "model__C"
    # Каждый из четырёх фолдов сохраняет примерно те же пропорции классов.
    cv = StratifiedKFold(4, shuffle=True, random_state=42)
    # Считаем F1 каждого вида отдельно, складываем и делим на число видов. Редкий вид так же важен, как частый.
    scoring = "f1_macro"
else:
    # Ridge сжимает большие коэффициенты квадратичным штрафом.
    linear = Ridge()
    # В каждом листе регрессор по умолчанию выдаёт среднее значение цели.
    tree = DecisionTreeRegressor(random_state=42)
    # Регрессионный лес усредняет числовые прогнозы деревьев.
    forest = RandomForestRegressor(random_state=42, n_estimators=80)
    # Так поиск поймёт, что нужно менять параметр alpha у модели внутри шага model.
    strength = "model__alpha"
    # Перемешиваем независимые наблюдения перед делением на четыре части.
    cv = KFold(4, shuffle=True, random_state=42)
    # Поиск выбирает максимум. Поэтому перед ошибкой ставят минус, чтобы −10 оказалось лучше −20.
    scoring = "neg_mean_absolute_error"

# Связываем подготовку и обучение. На каждом фолде они будут выполняться вместе.
pipeline = Pipeline([("prep", prep), ("model", linear)])
# Каждый словарь ниже отвечает за одну модель. В квадратных скобках перечислены значения, которые надо попробовать.
grid = [
    # Ключ strength подставляет C или alpha в зависимости от задачи.
    {"model": [linear], strength: [0.1, 1, 10]},
    # Сравниваем деревья с ограничениями глубины в три и шесть уровней.
    {"model": [tree], "model__max_depth": [3, 6]},
    # Задаём минимальное число обучающих строк в конечном листе.
    {"model": [forest], "model__min_samples_leaf": [1, 4]},
]
# Создаём объект поиска. Сам перебор начнётся только при вызове fit.
search = GridSearchCV(
    # Сохраняем оценки на обучении для сравнения с валидацией.
    pipeline, grid, cv=cv, scoring=scoring, return_train_score=True, error_score="raise"
)
# Пробуем настройки на учебных строках. Лучший вариант автоматически обучается ещё раз на всей учебной части.
search.fit(X_train, y_train)
# В таблице test означает валидационный фолд, rank=1 соответствует лучшему среднему.
cols = ["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
display(pd.DataFrame(search.cv_results_)[cols].sort_values("rank_test_score"))
print("Лучшие параметры", search.best_params_)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>params</th>
      <th>mean_train_score</th>
      <th>mean_test_score</th>
      <th>std_test_score</th>
      <th>rank_test_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>{'model': Ridge(), 'model__alpha': 1}</td>
      <td>-43.208034</td>
      <td>-45.270003</td>
      <td>1.651628</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'model': Ridge(), 'model__alpha': 10}</td>
      <td>-43.426755</td>
      <td>-45.288242</td>
      <td>1.711956</td>
      <td>2</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'model': Ridge(), 'model__alpha': 0.1}</td>
      <td>-43.180924</td>
      <td>-45.327537</td>
      <td>1.597284</td>
      <td>3</td>
    </tr>
    <tr>
      <th>6</th>
      <td>{'model': RandomForestRegressor(n_estimators=8...</td>
      <td>-28.575106</td>
      <td>-47.322304</td>
      <td>2.251322</td>
      <td>4</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'model': RandomForestRegressor(n_estimators=8...</td>
      <td>-17.987933</td>
      <td>-47.983010</td>
      <td>1.573778</td>
      <td>5</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'model': DecisionTreeRegressor(random_state=4...</td>
      <td>-42.322722</td>
      <td>-52.290428</td>
      <td>3.714205</td>
      <td>6</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'model': DecisionTreeRegressor(random_state=4...</td>
      <td>-26.351210</td>
      <td>-54.937172</td>
      <td>4.026947</td>
      <td>7</td>
    </tr>
  </tbody>
</table>

```text
Лучшие параметры {'model': Ridge(), 'model__alpha': 1}
```

<a name="s9"></a>


## 4. Контроль
mean_test_score в таблице выше относится к фолдам внутри train. Отложенная выборка появляется ниже. Большой разрыв train и CV подсказывает проверить переобучение. При отрицательной MAE значение −40 лучше −60. Для отчёта выводите ошибку с положительным знаком.

Если правильный ответ 100, а прогноз 130, величина ошибки равна 30. Для ответа 100 и прогноза 90 она равна 10. Среднее этих ошибок, MAE, равно 20. В нашем тесте MAE около 42,81 единицы показателя.

```python
# Только теперь открываем тест. Передаём сырые признаки, поскольку подготовка уже входит в best.
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Забираем готовую модель вместе с правилами заполнения пропусков и обработки столбцов.
best = search.best_estimator_
# Даём модели только вопросы из теста. Её ответы записываем в pred, чтобы сравнить с y_test.
pred = best.predict(X_test)
if classification:
    print(classification_report(y_test, pred, zero_division=0))
else:
    print(
        "MAE",
        # Усредняем модули отклонений, чтобы ошибки разных знаков не компенсировались.
        mean_absolute_error(y_test, pred),
        "RMSE",
        # Корень возвращает среднюю квадратичную ошибку в единицы цели.
        np.sqrt(mean_squared_error(y_test, pred)),
        "R²",
        # Сравниваем остаточный разброс с разбросом цели вокруг её среднего.
        r2_score(y_test, pred),
    )
```

```text
MAE 42.81199941834889 RMSE 53.7774540653439 R² 0.45414652070698214
```

<a name="s10"></a>


## 5. Выгрузка и контрольное чтение
Для демонстрации пишем во временную папку, которая очищается при выходе из with. Чтобы оставить результат, замените путь root на Path('result') и создайте её через mkdir(exist_ok=True). Вместо индекса используйте реальный ID из исходного файла в порядке X_test. Не сортируйте его отдельно.

Здесь сохраняется уже регрессор. Чтобы проверить файл, загружаем его и ещё раз подаём те же 89 строк. Если хотя бы одно число изменилось, проверка assert остановит программу.

```python
# После записи повторяем прогноз. Так можно обнаружить сохранение только последнего шага Pipeline.
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import joblib

# После выхода из блока Python удалит временную папку вместе с содержимым.
with TemporaryDirectory() as folder:
    root = Path(folder)
    # Записываем всю цепочку, включая обученные преобразования.
    joblib.dump(best, root / "model.joblib")
    # Загружаем созданный нами файл для контрольного прогноза.
    restored = joblib.load(root / "model.joblib")
    # Если после загрузки изменился хотя бы один ответ, Python остановится на этой строке.
    assert np.array_equal(restored.predict(X_test), pred)
    # Связываем прогнозы с исходными индексами в текущем порядке теста.
    output = pd.DataFrame({"row_id": X_test.index, "predict": pred})
    # Отключаем запись дополнительного столбца индекса.
    output.to_csv(root / "prediction.csv", index=False)
    # Режим w создаёт архив заново, ZIP_DEFLATED включает сжатие.
    with ZipFile(root / "data.zip", "w", ZIP_DEFLATED) as z:
        for name in ["model.joblib", "prediction.csv"]:
            # Второй аргумент задаёт имя внутри архива без локального пути.
            z.write(root / name, name)
    # Открываем готовый архив для проверки списка файлов и контрольных сумм.
    with ZipFile(root / "data.zip") as z:
        print(z.namelist(), z.testzip())
    display(output.head())
```

```text
['model.joblib', 'prediction.csv'] None
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>row_id</th>
      <th>predict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>287</td>
      <td>139.862774</td>
    </tr>
    <tr>
      <th>1</th>
      <td>211</td>
      <td>179.958241</td>
    </tr>
    <tr>
      <th>2</th>
      <td>72</td>
      <td>135.716875</td>
    </tr>
    <tr>
      <th>3</th>
      <td>321</td>
      <td>292.115782</td>
    </tr>
    <tr>
      <th>4</th>
      <td>73</td>
      <td>123.189315</td>
    </tr>
  </tbody>
</table>

<a name="s11"></a>


## Если появилась ошибка
| Сообщение | Что проверить |
|---|---|
| KeyError | Выведите repr имён полей, проверьте sep, пробелы, BOM и регистр |
| could not convert string to float | Найдите текст в числовых полях или добавьте кодирование |
| Input contains NaN | Проверьте отдельно X и y, затем бесконечности после деления |
| inconsistent numbers of samples | Соедините метки до удаления строк и фильтруйте общую таблицу |
| least populated class | Посчитайте объекты и группы каждого класса, уменьшите число фолдов |
| feature names should match | Сверьте вход с feature_names_in_, восстановите порядок, исключите цель |
| continuous target | Проверьте постановку и выберите регрессор для непрерывной цели |
| ROC AUC is not defined | В контрольной части отсутствует класс, пересмотрите схему валидации |

**Перед сдачей** перезапустите ядро и выполните все ячейки, сохраните выводы и графики. Откройте ZIP и проверьте имена. В выводе укажите количество строк, способ разделения, лидера CV, тестовую метрику, типичную ошибку и ограничение переноса.
