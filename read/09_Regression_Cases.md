[← Все темы](../README.md) · [Ноутбук](../09_Regression_Cases.ipynb)

# Особые задачи регрессии · нули, интервалы и время до события

**Содержание**

- [1. Много нулей · одна модель или две](#s1)
- [2. Неравная стоимость ошибок · медиана и верхний квантиль](#s2)
- [3. Событие ещё не наступило · Каплан–Майер и модель Кокса](#s3)


**Три разных вопроса.** Сколько клиент потратит за месяц? Какой запас покроет большую часть спроса? Через сколько дней произойдёт событие, если наблюдение иногда заканчивается раньше? Для первого случая сравним прямую и двухэтапную модели, для второго оценим квантили, для третьего учтём цензурирование.

<a name="s1"></a>


## 1. Много нулей · одна модель или две
Чек без покупки равен нулю. Вероятность покупки и её сумма могут зависеть от разных признаков. Если нужен средний расход, математическое ожидание равно вероятности покупки, умноженной на условный средний чек. Порог 0,5 подходит для отдельного решения «да или нет», но обнуляет вклад всех маловероятных покупок в сумму.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression, GammaRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor

SEED = 42
rng = np.random.default_rng(SEED)
df = pd.DataFrame({"visits": rng.poisson(3, 1200), "old_sum": rng.gamma(2, 450, 1200)})
# Частота визитов влияет на сам факт заказа. Прошлый расход влияет на его величину.
probability = 1 / (1 + np.exp(2.5 - 0.55 * df["visits"]))
purchase = rng.random(len(df)) < probability
df["amount"] = purchase * rng.gamma(5, (200 + 0.35 * df["old_sum"]) / 5)
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns="amount"), df["amount"], test_size=0.25, random_state=SEED
)
print("Доля нулей в train", y_train.eq(0).mean())
display(y_train.describe(), y_train[y_train > 0].describe())
```

```text
Доля нулей в train 0.6844444444444444
```

```text
count     900.000000
mean      161.342470
std       308.981247
min         0.000000
25%         0.000000
50%         0.000000
75%       237.941240
max      2006.090473
Name: amount, dtype: float64
```

```text
count     284.000000
mean      511.296559
std       351.728639
min        67.335016
25%       258.115730
50%       423.361934
75%       633.444707
max      2006.090473
Name: amount, dtype: float64
```

```python
def calculate_metrics_reg(y_true, y_pred):
    """RMSE выделяет крупные ошибки. Сдвиг показывает направление ошибки бюджета."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "Сдвиг среднего": np.mean(y_pred) - np.mean(y_true),
    }


def train_model(name, X_tr, y_tr):
    """Возвращает функцию для прогноза по новым строкам без доступа к их ответам."""
    if name == "Два этапа":
        positive = y_tr > 0
        # Классификатор видит все заявки, регрессор Gamma допускает только положительные чеки.
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        regressor = make_pipeline(StandardScaler(), GammaRegressor(alpha=0.05, max_iter=500))
        classifier.fit(X_tr, positive)
        regressor.fit(X_tr.loc[positive], y_tr.loc[positive])

        def predict(data):
            # На новых строках истинный признак покупки недоступен. Используем оценку вероятности.
            p = classifier.predict_proba(data)[:, 1]
            return p * regressor.predict(data)

        return predict
    models = {
        "Среднее": DummyRegressor(strategy="mean"),
        "Лес": RandomForestRegressor(n_estimators=80, min_samples_leaf=15, random_state=SEED),
    }
    model = models[name].fit(X_tr, y_tr)
    return model.predict
```

```python
cv = KFold(4, shuffle=True, random_state=SEED)
rows = []
for i, j in cv.split(X_train):
    # Все три варианта проверяем на одних и тех же людях.
    for name in ["Среднее", "Лес", "Два этапа"]:
        predict = train_model(name, X_train.iloc[i], y_train.iloc[i])
        rows.append(
            {
                "Модель": name,
                **calculate_metrics_reg(y_train.iloc[j], predict(X_train.iloc[j])),
            }
        )
comparison = pd.DataFrame(rows).groupby("Модель").mean().sort_values("RMSE")
display(comparison.round(3))
winner = comparison.index[0]
predict = train_model(winner, X_train, y_train)
pred = predict(X_test)
print(winner, calculate_metrics_reg(y_test, pred))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>MAE</th>
      <th>RMSE</th>
      <th>R2</th>
      <th>Сдвиг среднего</th>
    </tr>
    <tr>
      <th>Модель</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Два этапа</th>
      <td>192.113</td>
      <td>279.495</td>
      <td>0.174</td>
      <td>0.473</td>
    </tr>
    <tr>
      <th>Лес</th>
      <td>192.829</td>
      <td>283.000</td>
      <td>0.154</td>
      <td>1.258</td>
    </tr>
    <tr>
      <th>Среднее</th>
      <td>222.882</td>
      <td>308.047</td>
      <td>-0.002</td>
      <td>-0.000</td>
    </tr>
  </tbody>
</table>

```text
Два этапа {'MAE': 210.53911433459794, 'RMSE': 309.5846600112747, 'R2': 0.167326444068857, 'Сдвиг среднего': -14.201938106023107}
```

### Что объяснить
Оптимизируем RMSE, поскольку заказчику нужен средний расход и дорогие крупные ошибки. При большом числе нулей константа ноль может побеждать по MAE, но занижать общий бюджет. Два этапа разумны, если ноль действительно означает отсутствие события. Когда ноль означает неизвестный чек, сначала разбирайте пропуски. Для сохранения двухэтапной версии запишите обе обученные цепочки в словарь joblib, затем повторите умножение при прогнозе.

<a name="s2"></a>


## 2. Неравная стоимость ошибок · медиана и верхний квантиль
Если дефицит единицы в девять раз дороже избытка, нужный уровень равен 9/(9+1) = 0,9 при линейных потерях. Для линейной связи подойдёт QuantileRegressor, для нелинейной — градиентный бустинг с квантильной потерей. В этом опыте берём только положительные чеки и отвечаем на вопрос о величине при состоявшейся покупке.

```python
from sklearn.metrics import mean_pinball_loss
from sklearn.linear_model import QuantileRegressor

yes = y_train > 0
observed = y_test > 0
rows = []
for q in [0.5, 0.9]:
    models = {
        "Линейная": make_pipeline(
            StandardScaler(), QuantileRegressor(quantile=q, alpha=0.01, solver="highs")
        ),
        "Бустинг": GradientBoostingRegressor(
            loss="quantile", alpha=q, max_depth=2, random_state=SEED
        ),
    }
    for name, model in models.items():
        model.fit(X_train.loc[yes], y_train.loc[yes])
        estimate = model.predict(X_test.loc[observed])
        actual = y_test.loc[observed]
        # Доля чеков ниже границы в идеале близка к выбранному q.
        rows.append(
            [
                name,
                q,
                mean_pinball_loss(actual, estimate, alpha=q),
                (actual <= estimate).mean(),
            ]
        )
display(pd.DataFrame(rows, columns=["Модель", "q", "Pinball loss", "Покрытие"]).round(3))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Модель</th>
      <th>q</th>
      <th>Pinball loss</th>
      <th>Покрытие</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Линейная</td>
      <td>0.5</td>
      <td>115.703</td>
      <td>0.312</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Бустинг</td>
      <td>0.5</td>
      <td>125.543</td>
      <td>0.344</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Линейная</td>
      <td>0.9</td>
      <td>59.481</td>
      <td>0.839</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Бустинг</td>
      <td>0.9</td>
      <td>60.900</td>
      <td>0.806</td>
    </tr>
  </tbody>
</table>

### Как читать таблицу
Сравнивайте потери при одинаковом q. Для интервала 80% оцените отдельно уровни 0,1 и 0,9. Проверьте долю попаданий, ширину и пересечения границ. Номинальное покрытие не гарантирует одинаковое качество во всех группах. Если выбираете метод по этой таблице, используйте валидационную выборку и оставьте отдельный тест.

<a name="s3"></a>


## 3. Событие ещё не наступило · Каплан–Майер и модель Кокса
**Сигнал в условии** — есть время наблюдения и флаг события. Клиент был активен на последнюю дату наблюдения. Известно лишь, что длительность больше уже наблюдаемого срока. Это правое цензурирование. Удаление активных клиентов смещает оценку к коротким срокам. Каплан–Майер даёт общую кривую, Кокс учитывает характеристики клиента. Используем statsmodels.

```python
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.duration.hazard_regression import PHReg

rng = np.random.default_rng(SEED)
x = rng.normal(size=500)
# Два разных времени: наступление события и прекращение наблюдения.
event_time = rng.exponential(scale=100 * np.exp(-0.6 * x))
stop_time = rng.uniform(30, 180, len(x))
data = pd.DataFrame(
    {
        "days": np.minimum(event_time, stop_time),
        "event": (event_time <= stop_time).astype(int),
        "x": x,
    }
)
train, test = train_test_split(data, test_size=0.25, random_state=SEED)
km = SurvfuncRight(train["days"], train["event"])
# S(t) оценивает вероятность оставаться без события дольше t.
plt.step(np.r_[0, km.surv_times], np.r_[1, km.surv_prob], where="post")
plt.xlabel("Дни")
plt.ylabel("S(t)")
plt.show()
print("Медиана времени до события", km.quantile(0.5))
```

![Результат 1](img/09_Regression_Cases-1.png)

```text
Медиана времени до события 62.40499624422426
```

# В Коксе отдельную константу не добавляем. Базовый риск задаётся отдельно от коэффициентов.
cox = PHReg(train["days"],train[["x"]],status=train["event"]).fit()
print("Отношение рисков при росте x на единицу",np.exp(cox.params[0]))
risk = test[["x"]].to_numpy() @ cox.params

def concordance(days,event,risk):
    """Учебный C-index для непрерывных времён без совпадающих дат."""
    # Пара сравнима, если более раннее время — наблюдённое событие.
    earlier = (days[:,None]<days[None,:]) & (event[:,None]==1)
    if not earlier.any():
        return np.nan
    diff = (risk[:,None]-risk[None,:])[earlier]
    return np.mean((diff>0)+.5*(diff==0))
print("C-index",concordance(test.days.to_numpy(),test.event.to_numpy(),risk))

### Интерпретация
Отношение рисков больше единицы означает более высокую мгновенную интенсивность события при прочих равных. В модели Кокса отношение предполагается постоянным во времени. C-index близкий к 1 означает верный порядок рисков на сравнимых парах. Он не измеряет точность календарных дат. В примере времена непрерывны, квадратичный расчёт пар подходит только для небольших таблиц. При совпадающих временах и большой выборке применяйте готовую реализацию с указанными правилами обработки связей.
