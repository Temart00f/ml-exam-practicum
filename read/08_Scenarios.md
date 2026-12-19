[← Все темы](../README.md) · [Ноутбук](../08_Scenarios.ipynb)

# Как распознать задачу по формату данных

**Содержание**

- [1. Временной ряд · наивный прогноз, Ridge и лес](#s1)
- [2. Журнал событий, несколько файлов и JSON](#s2)
- [3. Текст · слова и символы](#s3)
- [4. Нет целевой переменной · KMeans, иерархия и DBSCAN](#s4)
- [5. Изображения · плоские пиксели и PCA](#s5)
- [6. Ранжирование · Precision@K, MRR и NDCG](#s6)


**Сначала определите момент прогноза.** Для завтрашнего спроса нужны прошлые дни. Для сообщения — текст на момент отправки. Для сегментации меток может вообще не быть. Каждый раздел после импортов можно читать отдельно.

Разделы независимы. Сначала нужны общие библиотеки из этой ячейки, потом можно перейти к нужному типу задачи. SEED фиксирует случайные числа для повторения опыта.

```python
# Общие импорты для независимых примеров. Фиксируем зерно перед генерацией демонстрационных данных.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error

SEED = 42
```

<a name="s1"></a>


## 1. Временной ряд · наивный прогноз, Ridge и лес
**Сигнал в условии** — «спрогнозировать спрос на следующий день». Сортируем по времени, проверяем одинаковый шаг и повторы дат. База для недельной сезонности — значение неделю назад. Ridge хорошо описывает плавный тренд, лес улавливает взаимодействия, но плохо продолжает рост за пределами обучающих данных.

### Зачем нужны shift и rolling
Утром 8 января хотим оценить продажи за день. Уже знаем, что за 5, 6 и 7 января продали 4, 5 и 6 товаров. Среднее равно 5. Продажи 8 января узнаем только вечером. В таблице показываем их рядом, чтобы проверить прогноз.

```python
from sklearn.model_selection import TimeSeriesSplit

# На каждую дату приходится одно наблюдение. Отсчёт продаж начинаем с нуля.
sales = pd.Series(range(12), index=pd.date_range("2025-01-01", periods=12))
# Напротив 8 января теперь стоит 6 — продажи за 7 января.
yesterday = sales.shift(1)
# Собираем три последних известных значения. Напротив 8 января получаем (4 + 5 + 6) / 3.
forecast = yesterday.rolling(3).mean()
display(pd.DataFrame({"Факт": sales, "Вчера": yesterday, "Прогноз": forecast}).tail())
assert forecast.loc["2025-01-08"] == 5
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Факт</th>
      <th>Вчера</th>
      <th>Прогноз</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2025-01-08</th>
      <td>7</td>
      <td>6.0</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>2025-01-09</th>
      <td>8</td>
      <td>7.0</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>2025-01-10</th>
      <td>9</td>
      <td>8.0</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>2025-01-11</th>
      <td>10</td>
      <td>9.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>2025-01-12</th>
      <td>11</td>
      <td>10.0</td>
      <td>9.0</td>
    </tr>
  </tbody>
</table>

### Зачем отдельно делить даты
Теперь проверим, какие дни попадут в обучение и проверку. Допустим, итог продаж поступает с задержкой в один день. Перед проверкой пропускаем один день через gap=1. Если задержки нет, можно взять gap=0. В следующем примере с готовыми ежедневными итогами используем именно этот вариант.

```python
# split возвращает номера позиций. Покажем вместо них понятные диапазоны дат.
for past, future in TimeSeriesSplit(n_splits=3, gap=1).split(sales):
    train_dates = sales.index[past].strftime("%d.%m")
    test_dates = sales.index[future].strftime("%d.%m")
    print(f"Учимся {train_dates[0]}–{train_dates[-1]}, проверяем {test_dates[0]}–{test_dates[-1]}")
```

```text
Учимся 01.01–02.01, проверяем 04.01–06.01
Учимся 01.01–05.01, проверяем 07.01–09.01
Учимся 01.01–08.01, проверяем 10.01–12.01
```

### Применяем тот же принцип к недельному спросу

Чтобы предсказать спрос на понедельник, используем продажи воскресенья, прошлого понедельника и среднее за семь завершённых дней. Продажи самого понедельника появятся позже, поэтому брать их в признаки нельзя.

```python
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

# Локальный генератор делает случайные данные повторяемыми при запуске с начала.
rng = np.random.default_rng(SEED)
# Создаём 210 последовательных календарных дней.
dates = pd.date_range("2025-01-01", periods=210)
df = pd.DataFrame(
    {
        "date": dates,
        "demand": 100
        # Добавляем линейный рост спроса на 0,2 единицы в день.
        + 0.2 * np.arange(len(dates))
        # Моделируем повторяющийся семидневный цикл с амплитудой 20.
        + 20 * np.sin(2 * np.pi * dates.dayofweek / 7)
        # Добавляем независимый шум со стандартным отклонением 4.
        + rng.normal(0, 4, len(dates)),
    }
)
# Сортируем наблюдения по времени и используем дату как индекс.
df = df.sort_values("date").set_index("date")
# Проверяем отсутствие дублей и пропущенных дней до применения сдвигов.
assert df.index.is_unique and pd.infer_freq(df.index) == "D"


def add_time_features(data):
    """Строит признаки, доступные до начала прогнозируемого дня."""
    result = data.copy()
    # Сначала сдвигаем, затем усредняем. Иначе в среднее попадёт сам ответ.
    result["lag_1"] = result["demand"].shift(1)
    # Берём тот же день недели из предыдущей недели.
    result["lag_7"] = result["demand"].shift(7)
    # В lag_1 уже лежит вчерашний спрос. Поэтому окно из семи чисел заканчивается вчерашним днём.
    result["mean_7"] = result["lag_1"].rolling(7).mean()
    # Пара синус-косинус сохраняет соседство воскресенья и понедельника.
    angle = 2 * np.pi * result.index.dayofweek / 7
    # Первая координата циклического представления дня недели.
    result["sin"] = np.sin(angle)
    # Вторая координата различает дни с одинаковым синусом.
    result["cos"] = np.cos(angle)
    # Добавляем порядковый номер дня, чтобы модель могла описать тренд.
    result["day"] = np.arange(len(result))
    # Убираем начальные даты, для которых ещё не накоплена история.
    return result.dropna()


data = add_time_features(df)
display(data.head(3))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>demand</th>
      <th>lag_1</th>
      <th>lag_7</th>
      <th>mean_7</th>
      <th>sin</th>
      <th>cos</th>
      <th>day</th>
    </tr>
    <tr>
      <th>date</th>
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
      <th>2025-01-08</th>
      <td>119.633588</td>
      <td>117.347991</td>
      <td>120.717427</td>
      <td>99.360214</td>
      <td>0.974928</td>
      <td>-0.222521</td>
      <td>7</td>
    </tr>
    <tr>
      <th>2025-01-09</th>
      <td>110.210470</td>
      <td>119.633588</td>
      <td>104.717738</td>
      <td>99.205380</td>
      <td>0.433884</td>
      <td>-0.900969</td>
      <td>8</td>
    </tr>
    <tr>
      <th>2025-01-10</th>
      <td>89.710150</td>
      <td>110.210470</td>
      <td>94.724130</td>
      <td>99.990056</td>
      <td>-0.433884</td>
      <td>-0.900969</td>
      <td>9</td>
    </tr>
  </tbody>
</table>

Сравниваем три ответа на вопрос «сколько купят завтра?». Можно повторить продажи недельной давности, продолжить тренд с помощью Ridge или использовать лес. Для честной проверки даты обучения всегда идут раньше дат проверки.

```python
# Исключаем текущий спрос из входов, оставляя только доступные признаки.
X = data.drop(columns="demand")
y = data["demand"]
# Последние четыре недели имитируют последовательное внедрение.
X_train, X_test = X.iloc[:-28], X.iloc[-28:]
# Разделяем ответы на тех же календарных границах.
y_train, y_test = y.iloc[:-28], y.iloc[-28:]
# Четыре раза проверяем прогноз на следующих 21 сутках после обучения.
cv = TimeSeriesSplit(n_splits=4, test_size=21)
models = {
    # Линейная модель получает стандартизованные признаки и L2-штраф.
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1)),
    # Ограничиваем размер листьев, чтобы сгладить локальный прогноз леса.
    "Лес": RandomForestRegressor(n_estimators=80, min_samples_leaf=3, random_state=SEED),
}
errors = {}
for name, model in models.items():
    # sklearn возвращает отрицательную ошибку, возвращаем денежные или натуральные единицы.
    errors[name] = -cross_val_score(
        model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
    )
errors["Неделю назад"] = np.array(
    [
        # Измеряем ошибку переноса спроса недельной давности на текущие даты.
        mean_absolute_error(y_train.iloc[j], X_train.iloc[j]["lag_7"])
        # Используем те же периоды проверки, что и у обучаемых моделей.
        for i, j in cv.split(X_train)
    ]
)
display(pd.DataFrame(errors).round(2))
# Находим имя метода с наименьшей средней ошибкой.
winner = pd.DataFrame(errors).mean().idxmin()
if winner == "Неделю назад":
    # Для сезонной базы достаточно взять уже рассчитанный недельный лаг.
    pred = X_test["lag_7"].to_numpy()
else:
    # Обучаем только выбранный метод на всей истории и прогнозируем последние даты.
    pred = models[winner].fit(X_train, y_train).predict(X_test)
print("Выбран метод", winner, "MAE", mean_absolute_error(y_test, pred))
# Совмещаем фактические и прогнозные значения на одной временной оси.
pd.DataFrame({"Факт": y_test, "Прогноз": pred}).plot(figsize=(9, 3))
plt.show()
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Ridge</th>
      <th>Лес</th>
      <th>Неделю назад</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2.99</td>
      <td>4.64</td>
      <td>3.49</td>
    </tr>
    <tr>
      <th>1</th>
      <td>3.70</td>
      <td>5.78</td>
      <td>4.74</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2.79</td>
      <td>3.42</td>
      <td>4.08</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3.06</td>
      <td>4.01</td>
      <td>4.40</td>
    </tr>
  </tbody>
</table>

```text
Выбран метод Ridge MAE 3.2250652280795493
```

![Результат 1](img/08_Scenarios-1.png)

### Что изменится при другом горизонте
По среднему MAE фолдов выбрана Ridge. На последних 28 днях она ошиблась в среднем на 3,23 единицы спроса. Здесь каждый вечер известен сегодняшний факт. Для одновременного прогноза на 28 дней использовать вчерашний факт на 28-й день нельзя. Обучите отдельные модели для горизонтов h с shift(h) перед rolling либо рекурсивно подставляйте прошлые прогнозы. При нескольких магазинах делайте сдвиги внутри магазина и делите календарь по общим датам.

Если модель ошибается в среднем на 4 товара, а недельный сдвиг на истории — на 5, то MASE = 4/5 = 0,8. Значение меньше единицы означает, что ошибка модели ниже этой базовой ошибки.

```python
def calculate_metrics_reg(actual, predicted, history, season=7):
    """Сравнивает ошибку с сезонной базой, оценённой только по прошлому."""
    # Переходим к массивам для вычислений по позициям без выравнивания индексов pandas.
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    # Убираем знак ошибки для каждого наблюдения.
    error = np.abs(actual - predicted)
    # Складываем модули факта и прогноза для симметричной нормировки.
    denominator = np.abs(actual) + np.abs(predicted)
    # Для двух нулей вклад в sMAPE считаем равным нулю. Здесь диапазон от 0 до 200%.
    smape = np.divide(2 * error, denominator, out=np.zeros(len(error)), where=denominator > 0)
    # Вычисляем среднюю ошибку сезонного сдвига на истории обучения.
    scale = pd.Series(history).diff(season).abs().mean()
    return {
        "MAE": error.mean(),
        # Переводим среднюю относительную ошибку в проценты.
        "sMAPE, %": 100 * smape.mean(),
        # Делим MAE на ошибку базы. При нулевой шкале результат не определён.
        "MASE": error.mean() / scale if scale > 0 else np.nan,
    }


print(calculate_metrics_reg(y_test, pred, y_train))
```

```text
{'MAE': 3.2250652280795493, 'sMAPE, %': 2.318273099542409, 'MASE': 0.7933585667076921}
```

### Чтение MASE
При MASE меньше единицы средняя ошибка ниже средней ошибки сезонного сдвига на истории. Для прямого сравнения на новых датах также посчитайте наивный прогноз на тех же днях. При постоянном ряде знаменатель равен нулю. Для данных с нулями проверяйте MAE рядом с относительными метриками.

<a name="s2"></a>


## 2. Журнал событий, несколько файлов и JSON
**Сигнал** — много операций на одного клиента, один ответ на клиента. Группируем только известные к дате решения события. Если спрашивают следующее событие по каждой строке, вместо сводки используем групповой сдвиг. Для плоского JSON подходит DataFrame, для вложенных записей — json_normalize.

У клиента 01 две покупки на 10 и 30. После группировки должна получиться одна строка с количеством 2, суммой 40 и средним 20. У клиента 03 покупок нет, поэтому количество равно нулю, а средний чек неизвестен.

```python
payload = [
    {
        "user": {"id": "01"},
        "events": [{"date": "2025-03-01", "sum": 10}, {"date": "2025-03-03", "sum": 30}],
    },
    {
        "user": {"id": "02"},
        "events": [{"date": "2025-03-01", "sum": 50}, {"date": "2025-04-04", "sum": 90}],
    },
]
# Разворачиваем каждое событие в строку и переносим туда ID из родительского объекта.
events = pd.json_normalize(payload, record_path="events", meta=[["user", "id"]])
# Переводим строки в даты для сравнения и вычисления интервалов.
events["date"] = pd.to_datetime(events["date"])
# Выстраиваем события каждого пользователя в хронологическом порядке.
events = events.sort_values(["user.id", "date"])
# Расход апреля недоступен при решении в начале апреля.
past = events.loc[events["date"] < pd.Timestamp("2025-04-01")].copy()
# Сдвигаем сумму внутри клиента, исключая перенос чужой покупки.
past["previous"] = past.groupby("user.id")["sum"].shift(1)
# Сворачиваем историю до одной строки на пользователя.
summary = past.groupby("user.id").agg(
    # Задаём имена агрегатов, исходные поля и функции для их вычисления.
    count=("sum", "size"), total=("sum", "sum"), average=("sum", "mean"), last=("date", "max")
)
# Находим число полных дней от последней операции до даты решения.
summary["days_since"] = (pd.Timestamp("2025-04-01") - summary["last"]).dt.days
# Левое соединение сохраняет клиентов без операций. Ноль операций и неизвестная средняя различаются.
clients = pd.DataFrame({"user.id": ["01", "02", "03"]})
# Сохраняем всех клиентов и запрещаем размножение строк при слиянии.
result = clients.merge(summary, on="user.id", how="left", validate="one_to_one")
# Для клиентов без операций обнуляем количество и сумму, сохраняя неизвестное среднее.
result[["count", "total"]] = result[["count", "total"]].fillna(0)
display(past, result)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>date</th>
      <th>sum</th>
      <th>user.id</th>
      <th>previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-03-01</td>
      <td>10</td>
      <td>01</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2025-03-03</td>
      <td>30</td>
      <td>01</td>
      <td>10.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2025-03-01</td>
      <td>50</td>
      <td>02</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>user.id</th>
      <th>count</th>
      <th>total</th>
      <th>average</th>
      <th>last</th>
      <th>days_since</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>01</td>
      <td>2.0</td>
      <td>40.0</td>
      <td>20.0</td>
      <td>2025-03-03</td>
      <td>29.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>02</td>
      <td>1.0</td>
      <td>50.0</td>
      <td>50.0</td>
      <td>2025-03-01</td>
      <td>31.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>03</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>

<a name="s3"></a>


## 3. Текст · слова и символы
**Сигнал** — отзыв, тема заявки, комментарий. TF-IDF снижает вес общих слов. Словесные пары сохраняют выражения, символьные фрагменты устойчивее к окончаниям и части опечаток. Логистическая регрессия даёт вероятности, LinearSVC удобен для разреженных матриц, MultinomialNB требует неотрицательных входов. Словарь и IDF обучаются внутри фолда.

В сообщении «забыл пароль» можно искать слова целиком или части слов. Части помогают заметить сходство между «пароль» и «пароля». Сравниваем оба способа на одних и тех же фразах.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold

texts = [
    "забыл пароль",
    "не работает вход",
    "сбросить пароль",
    "ошибка входа",
    "пароль забыт",
    "восстановить вход",
    "не пришел заказ",
    "где заказ",
    "задержка доставки",
    "заказ опоздал",
    "срок доставки",
    "перенос доставки",
]
# Порядок меток должен совпадать с порядком текстов.
labels = ["доступ"] * 6 + ["доставка"] * 6
# Для каждого разбиения сохраняем соотношение тем обращений.
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
variants = {
    # Учитываем отдельные слова и соседние пары слов.
    "слова": TfidfVectorizer(ngram_range=(1, 2)),
    # Извлекаем фрагменты длиной от трёх до пяти символов внутри границ слов.
    "символы": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
}
# Сравниваем два представления одинаковых сообщений.
for representation, vectorizer in variants.items():
    # Для каждого представления по очереди проверяем три классификатора.
    for model in [LogisticRegression(), LinearSVC(), MultinomialNB()]:
        # cross_val_score клонирует цепочку перед каждым обучением.
        pipe = make_pipeline(vectorizer, model)
        # Сравниваем качество с одинаковым весом обеих тем.
        scores = cross_val_score(pipe, texts, labels, cv=cv, scoring="f1_macro")
        print(representation, type(model).__name__, scores.round(2))
```

```text
слова LogisticRegression [1.   0.73 1.  ]
слова LinearSVC [1. 1. 1.]
слова MultinomialNB [1.   0.73 1.  ]
символы LogisticRegression [1. 1. 1.]
символы LinearSVC [1. 1. 1.]
символы MultinomialNB [1. 1. 1.]
```

### Вывод
Двенадцать фраз демонстрируют API. Одна ошибка заметно меняет F1, поэтому по ним нельзя уверенно выбрать промышленный алгоритм. При реальной выгрузке уберите одинаковые шаблоны между частями и разделяйте сообщения одного диалога вместе. Пустые тексты заполните пустой строкой, проверьте, остались ли слова после фильтрации.

<a name="s4"></a>


## 4. Нет целевой переменной · KMeans, иерархия и DBSCAN
**Сигнал** — «выделить группы похожих клиентов». Для компактных групп попробуйте KMeans, для вложенных групп — агломеративный метод, для областей плотности с шумом — DBSCAN. У первых двух задаём число кластеров. У DBSCAN задаём радиус и минимум соседей, метка −1 означает шум. Проекция PCA помогает посмотреть на разбиение.

Правильных ответов у нас нет. Просим алгоритмы собрать похожие точки в группы. Номера групп условны. Проверяем, близки ли точки внутри группы и далеко ли они от соседних групп.

```python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Генерируем облака точек. Символом подчёркивания обозначаем неиспользуемые метки.
X, _ = make_blobs(n_samples=240, n_features=4, centers=3, random_state=SEED)
# Истинные метки генератора не участвуют ни в подборе, ни в оценке.
Z = StandardScaler().fit_transform(X)
# Для рисунка сохраняем две главные компоненты, сами группы строим в полном пространстве.
points = PCA(n_components=2).fit_transform(Z)
models = {
    # Проверяем два центра, выбирая лучший результат из десяти инициализаций.
    "KMeans 2": KMeans(n_clusters=2, n_init=10, random_state=SEED),
    # Меняем только число центров для проверки гипотезы о трёх группах.
    "KMeans 3": KMeans(n_clusters=3, n_init=10, random_state=SEED),
    # Объединяем близкие группы до получения трёх кластеров.
    "Иерархия": AgglomerativeClustering(n_clusters=3),
    # Радиус окрестности равен 0,55. Для ядра нужно пять точек, включая саму точку.
    "DBSCAN": DBSCAN(eps=0.55, min_samples=5),
}
fig, axes = plt.subplots(1, 4, figsize=(13, 3), layout="constrained")
# Каждой модели сопоставляем отдельную область рисунка.
for ax, (name, model) in zip(axes, models.items()):
    # В одном вызове находим группы и получаем номер группы для каждой строки.
    labels = model.fit_predict(Z)
    # Исключаем шум DBSCAN из расчёта силуэта.
    keep = labels != -1
    # Считаем уникальные номера кластеров среди оставшихся объектов.
    k = len(set(labels[keep]))
    # Для одного кластера силуэт не определён. Шум учитываем отдельной долей.
    score = silhouette_score(Z[keep], labels[keep]) if 1 < k < keep.sum() else np.nan
    print(name, "групп", k, "силуэт", round(score, 3), "шум", round(1 - keep.mean(), 3))
    # Координаты берём из проекции PCA, цвет определяется найденной группой.
    ax.scatter(points[:, 0], points[:, 1], c=labels, s=12)
    ax.set_title(name)
plt.show()
```

```text
KMeans 2 групп 2 силуэт 0.609 шум 0.0
KMeans 3 групп 3 силуэт 0.816 шум 0.0
Иерархия групп 3 силуэт 0.816 шум 0.0
DBSCAN групп 3 силуэт 0.818 шум 0.004
```

![Результат 2](img/08_Scenarios-2.png)

### Как защитить выбор
Силуэт ближе к 1 означает лучшее отделение групп в выбранном пространстве. Высокое значение при большой доле отброшенного шума требует проверки. Сравните размеры и медианы сегментов, устойчивость при смене seed. Для отнесения нового клиента у KMeans есть predict, стандартные DBSCAN и AgglomerativeClustering такого метода не дают.

<a name="s5"></a>


## 5. Изображения · плоские пиксели и PCA
**Сигнал** — одна картинка и метка. Для небольших одинаково выровненных изображений сравните KNN с SVM после сжатия. При разных размерах сначала приведите изображения к общей форме. Копии одной фотографии и аугментации должны принадлежать одной части. При нескольких кадрах одного объекта разделяйте по ID объекта.

Картинка цифры состоит из восьми строк по восемь пикселей. Превращаем её в строку из 64 чисел. Первый метод ищет похожие картинки, второй сначала сокращает число признаков и затем различает цифры.

```python
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

digits = load_digits()
# В наборе 8 на 8 пикселей со значениями от 0 до 16. Делитель задан форматом датчика.
X = digits.images.reshape(len(digits.images), -1) / 16
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    # Сохраняем доли всех десяти цифр при разделении.
    X, digits.target, stratify=digits.target, random_state=SEED
)
models = {
    # Определяем цифру голосованием пяти ближайших изображений.
    "KNN": KNeighborsClassifier(n_neighbors=5),
    # Выбираем число компонент по доле сохранённой дисперсии и обучаем SVM.
    "PCA + SVM": make_pipeline(PCA(n_components=0.95), SVC(C=5)),
}
for name, model in models.items():
    # PCA сохраняет 95% дисперсии только на обучающей части каждого фолда.
    print(name, cross_val_score(model, X_train, y_train, cv=3, scoring="f1_macro").round(3))
```

```text
KNN [0.987 0.984 0.982]
PCA + SVM [0.993 0.987 0.996]
```

<a name="s6"></a>


## 6. Ранжирование · Precision@K, MRR и NDCG
**Сигнал** — нужно отсортировать товары внутри запроса. Для ответа «сколько полезных в тройке» используйте Precision@3. Если нужно быстро найти первый верный документ, подходит MRR. При разных степенях полезности NDCG учитывает ещё и позицию. Разделяйте по запросам, иначе документы одной выдачи окажутся по обе стороны.

У каждого запроса четыре документа. Модель назначает им баллы. Сначала расставляем документы от большего балла к меньшему, затем проверяем, на каком месте появился первый полезный ответ.

```python
from sklearn.metrics import ndcg_score

# В каждой строке задаём истинную полезность документов одного запроса.
relevance = np.array([[0, 3, 1, 0], [0, 0, 2, 1]])
# Записываем оценки модели в том же порядке документов, что и в эталоне.
scores = np.array([[0.9, 0.8, 0.5, 0.1], [0.1, 0.2, 0.9, 0.4]])
# Получаем позиции документов от максимального балла к минимальному отдельно по запросам.
order = np.argsort(-scores, axis=1)
# Сортировка своя для каждого запроса. Релевантным считаем любой положительный балл.
ranked = np.take_along_axis(relevance, order, axis=1)
reciprocal = []
for row in ranked:
    # Находим позиции всех документов с ненулевой полезностью.
    hits = np.flatnonzero(row > 0)
    # Переводим индекс в ранг с единицы. Если совпадений нет, вклад равен нулю.
    reciprocal.append(1 / (hits[0] + 1) if len(hits) else 0)
print("Порядок полезности", ranked)
print("Precision@3", (ranked[:, :3] > 0).mean(), "MRR", np.mean(reciprocal))
# Ограничиваем расчёт первыми тремя позициями каждого запроса.
print("NDCG@3", ndcg_score(relevance, scores, k=3))
```

```text
Порядок полезности [[0 3 1 0]
 [2 1 0 0]]
Precision@3 0.6666666666666666 MRR 0.75
NDCG@3 0.8295009024012066
```

### Проверка вручную
В первом запросе полезный документ стоит вторым, во втором — первым. Поэтому MRR = (1/2 + 1)/2 = 0,75. В каждом списке из трёх документов полезны два. Перестановка двух полезных ответов оставит Precision@3 прежней, но может изменить NDCG.
