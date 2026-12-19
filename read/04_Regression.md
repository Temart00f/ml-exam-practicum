[← Все темы](../README.md) · [Ноутбук](../04_Regression.ipynb)

# Регрессия · прогноз числа и разбор ошибок

**Содержание**

- [Одинаковые фолды и метрика](#s1)
- [OLS · линейная регрессия](#s2)
- [Ridge · L2](#s3)
- [Lasso · L1](#s4)
- [ElasticNet · смешанный штраф](#s5)
- [Huber · устойчивое обучение](#s6)
- [Polynomial · взаимодействия](#s7)
- [KNN · локальное среднее](#s8)
- [SVR · коридор ошибки](#s9)
- [Tree · сегменты](#s10)
- [Forest · усреднение](#s11)
- [Boosting · исправление ошибок](#s12)
- [Оценка и диагностика](#s13)
- [Скошенная положительная цель](#s14)


**Когда применять** — цена, длительность, расход, объём. Сначала уточните единицу цели и момент прогноза. Удалите поля, которые появятся позже. Встроенный набор diabetes из sklearn подходит для учебного сравнения числовых моделей. Здесь прогнозируем числовой индекс. pandas оформляет результаты, matplotlib показывает ошибки.

[Сравнение](#cv) · [Диагностика](#diag) · [Логарифм](#log)

<a name="cv"></a>

<a name="s1"></a>


## Одинаковые фолды и метрика
Выбираем MAE, если промах на 10 единиц примерно вдвое дороже промаха на 5. Тогда разумная константа — медиана. Для квадратичной ошибки базовой константой служит среднее. sklearn максимизирует scoring, поэтому neg_mean_absolute_error нужно сменить знак ровно один раз. Для повторов клиентов замените KFold на GroupKFold и передайте groups в fit.

```python
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Берём встроенный пример. Для своего файла подставьте таблицу без цели и отдельную серию ответов.
data, target = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
# Все четыре объекта получаем одним вызовом. Так строки и ответы перемешиваются вместе.
X_train, X_test, y_train, y_test = train_test_split(
    data, target, test_size=0.2, random_state=42
)
cv = KFold(5, shuffle=True, random_state=42)
```

```python
runs = {}


def build_pipeline(model, scale):
    """Собирает преобразования заново для каждой конфигурации."""
    # Деревья используют порядок значений. Для них оставляем шаг масштаба пустым.
    scaler = StandardScaler() if scale else "passthrough"
    return Pipeline(
        [("fill", SimpleImputer(strategy="median")), ("scale", scaler), ("reg", model)]
    )


def compare(name, model, params, scale=False):
    """Подбирает настройки на train и сохраняет лучший вариант для итоговой таблицы."""
    pipeline = build_pipeline(model, scale)
    # Например, max_depth превращается в reg__max_depth. reg — имя последнего шага.
    grid = {"reg__" + param: values for param, values in params.items()}
    search = GridSearchCV(
        pipeline, grid, cv=cv, scoring="neg_mean_absolute_error", error_score="raise"
    )
    # Обучение видит только train. Преобразования оцениваются заново внутри каждого фолда.
    search.fit(X_train, y_train)
    runs[name] = search
    # Среднее сравниваем вместе с разбросом на разных фолдах.
    index = search.best_index_
    print(name, "MAE", round(-search.best_score_, 4), search.best_params_)
    print("Разброс", round(search.cv_results_["std_test_score"][index], 4))


display(y_train.describe())
```

```text
count    353.000000
mean     153.736544
std       78.061902
min       25.000000
25%       86.000000
50%      142.000000
75%      214.000000
max      346.000000
Name: target, dtype: float64
```

```python
# Базовая модель игнорирует признаки. Её результат показывает, что даёт одно знание распределения цели.
compare("База", DummyRegressor(strategy="median"), {})
```

```text
База MAE 66.4711 {}
Разброс 4.8025
```

<a name="s2"></a>


## OLS · линейная регрессия
Минимизирует сумму квадратов остатков. Начните с неё при приблизительно аддитивных эффектах. Коэффициент показывает изменение прогноза при увеличении признака на единицу и фиксированных остальных. Сильно связанные признаки делают отдельные веса нестабильными. Квадрат ошибки усиливает влияние крайних наблюдений.

```python
# У базовой линейной модели пустая сетка. Это один кандидат, который проходит все фолды.
compare("OLS", LinearRegression(), {}, scale=False)
```

```text
OLS MAE 45.0482 {}
Разброс 1.7725
```

<a name="s3"></a>


## Ridge · L2
К сумме квадратов добавляется штраф alpha за сумму квадратов весов. Это стабилизирует решение при коррелирующих полях. Чем больше alpha, тем сильнее сжатие. Масштабируем до обучения, иначе штраф по-разному действует на рубли и тысячи рублей.

```python
# Проверяем несколько порядков силы L2. Более сильное сжатие может помочь при связанных признаках.
compare("Ridge", Ridge(), {"alpha": [0.01, 1, 10, 100, 1000]}, scale=True)
```

```text
Ridge MAE 44.9989 {'reg__alpha': 1}
Разброс 1.8079
```

<a name="s4"></a>


## Lasso · L1
Штраф на абсолютные значения способен обнулить коэффициенты. Подходит для разреженного решения. Из похожих полей алгоритм может нестабильно выбирать одно. Проверяйте число ненулевых весов и сходимость. Слишком большая alpha оставит почти одну константу.

```python
# Расширяем лимит итераций для слабого штрафа. При сильном штрафе часть коэффициентов станет нулевой.
compare("Lasso", Lasso(max_iter=20000), {"alpha": [0.01, 0.1, 1, 5, 20]}, scale=True)
```

```text
Lasso MAE 44.9556 {'reg__alpha': 0.1}
Разброс 1.8367
```

<a name="s5"></a>


## ElasticNet · смешанный штраф
Для нескольких групп связанных переменных объединяем L1 и L2. l1_ratio у 1 приближает Lasso, у 0 усиливает долю L2. Совместно выбираем величину и состав штрафа. Значения alpha разных семейств напрямую несопоставимы.

```python
# В каждой точке сетки проверяем общую силу и долю L1.
compare(
    "ElasticNet",
    ElasticNet(max_iter=20000),
    {"alpha": [0.1, 1, 5], "l1_ratio": [0.2, 0.8]},
    scale=True,
)
```

```text
ElasticNet MAE 45.0171 {'reg__alpha': 0.1, 'reg__l1_ratio': 0.8}
Разброс 1.913
```

<a name="s6"></a>


## Huber · устойчивое обучение
Вблизи нуля ошибка квадратичная, на больших остатках линейная. Уместно при редких экстремальных ответах. Чем меньше epsilon, тем раньше ослабляется вклад большого остатка. Ошибочные единицы и аномальные входные признаки всё равно проверяйте отдельно.

```python
# Малый epsilon раньше ограничивает влияние большой ошибки на обучение.
compare("Huber", HuberRegressor(max_iter=1000), {"epsilon": [1.2, 1.5, 2]}, scale=True)
```

```text
Huber MAE 45.0519 {'reg__epsilon': 2}
Разброс 1.7853
```

<a name="s7"></a>


## Polynomial · взаимодействия
Добавляем квадраты и попарные произведения, затем нормируем новые столбцы и используем Ridge. Подходит для плавного изгиба при малом числе входов. include_bias=False убирает дублирующую константу. Высокие степени быстро увеличивают число полей и риск плохой экстраполяции.

```python
# Префикс ridge__ адресует внутреннюю регрессию. Код сравнения добавит внешний префикс reg__.
compare(
    "Polynomial",
    make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge()),
    {"ridge__alpha": [10, 100, 1000]},
    scale=True,
)
```

```text
Polynomial MAE 46.3608 {'reg__ridge__alpha': 100}
Разброс 2.0183
```

<a name="s8"></a>


## KNN · локальное среднее
Прогноз равен среднему соседних ответов. Малое k делает поверхность неровной, большое приближает её к общему среднему. Взвешивание по расстоянию подчёркивает ближайшие примеры. Вне диапазона известных ответов такой прогноз не выйдет.

```python
# Проверяем, полезнее ли больший круг соседей и больший вес ближайших. Масштабируем до подсчёта расстояний.
compare(
    "KNN",
    KNeighborsRegressor(),
    {"n_neighbors": [5, 15, 35], "weights": ["uniform", "distance"]},
    scale=True,
)
```

```text
KNN MAE 47.5883 {'reg__n_neighbors': 15, 'reg__weights': 'distance'}
Разброс 4.0374
```

<a name="s9"></a>


## SVR · коридор ошибки
Ошибки в пределах epsilon не штрафуются. Задайте его в единицах цели. C регулирует стоимость выхода из коридора, gamma — локальность RBF. Работает на умеренных объёмах. При изменении масштаба y подбирайте параметры повторно.

```python
# epsilon задаём в единицах индекса. Одновременно проверяем стоимость выхода за допустимый коридор.
compare(
    "SVR",
    SVR(),
    {"C": [10, 100, 500], "epsilon": [5, 15], "gamma": ["scale", 0.01]},
    scale=True,
)
```

```text
SVR MAE 44.9418 {'reg__C': 100, 'reg__epsilon': 15, 'reg__gamma': 0.01}
Разброс 1.9614
```

<a name="s10"></a>


## Tree · сегменты
При squared_error дерево делит строки так, чтобы уменьшить сумму квадратов внутри листьев, и возвращает среднее в листе. При absolute_error прогнозирует медиану. Полезно для пороговых правил. Увеличение min_samples_leaf сглаживает прогноз.

```python
# Проверяем глубину вместе с минимальным размером листа. Так ограничиваем правила для единичных строк.
compare(
    "Tree",
    DecisionTreeRegressor(random_state=42),
    {"max_depth": [3, 6], "min_samples_leaf": [5, 20]},
    scale=False,
)
```

```text
Tree MAE 51.4161 {'reg__max_depth': 6, 'reg__min_samples_leaf': 20}
Разброс 3.1186
```

<a name="s11"></a>


## Forest · усреднение
Лес усредняет деревья и уменьшает разброс единичного дерева. Подходит при взаимодействиях без явной формулы. Ограничивайте размер листьев, меняйте долю признаков. В задачах с растущим временным трендом лес слабо экстраполирует за известный диапазон.

```python
# Доли полей влияют на сходство деревьев. Фиксируем зерно, чтобы оно не менялось между вариантами.
compare(
    "Forest",
    RandomForestRegressor(n_estimators=70, random_state=42),
    {"min_samples_leaf": [2, 10], "max_features": [0.6, 1.0]},
    scale=False,
)
```

```text
Forest MAE 47.7586 {'reg__max_features': 1.0, 'reg__min_samples_leaf': 10}
Разброс 2.9889
```

<a name="s12"></a>


## Boosting · исправление ошибок
При квадратичной потере следующее дерево приближает остатки предыдущей суммы. Небольшие деревья и малый шаг снижают риск переобучения. Подбирайте learning_rate вместе с n_estimators. Для асимметричной стоимости ошибки рассмотрите loss='quantile' и нужный квантиль alpha.

```python
# Меньший шаг делает вклад очередного дерева слабее. Сравниваем настройки на тех же фолдах.
compare(
    "Boosting",
    GradientBoostingRegressor(max_depth=2, random_state=42),
    {"learning_rate": [0.03, 0.1], "n_estimators": [50, 120]},
    scale=False,
)
```

```text
Boosting MAE 47.6528 {'reg__learning_rate': 0.1, 'reg__n_estimators': 120}
Разброс 4.0005
```

<a name="diag"></a>

<a name="s13"></a>


## Оценка и диагностика
MAE — средний модуль ошибки, RMSE возвращает корень из среднего квадрата в единицы цели и сильнее реагирует на крупные ошибки. R² = 1 − SSE/SST сравнивает с константой, равной среднему проверяемого y. Может быть отрицательным. Это не процент правильных прогнозов. MAPE делит на фактическое значение и становится ненадёжной около нуля. sklearn возвращает долю, для процентов умножьте на 100.

```python
# Меняем знак ошибки перед сортировкой. Первая строка соответствует минимальной MAE.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

scores = pd.Series({k: -r.best_score_ for k, r in runs.items()}).sort_values()
display(scores)
best = runs[scores.index[0]].best_estimator_
pred = best.predict(X_test)
err = y_test - pred
print("Выбор", scores.index[0])
print(
    "MAE",
    mean_absolute_error(y_test, pred),
    "RMSE",
    np.sqrt(mean_squared_error(y_test, pred)),
    "R²",
    r2_score(y_test, pred),
)
print("У 90% строк модуль ошибки не выше", err.abs().quantile(0.9))
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax[0].scatter(y_test, pred, alpha=0.6)
ax[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--")
ax[0].set(xlabel="Факт", ylabel="Прогноз")
ax[1].scatter(pred, err, alpha=0.6)
ax[1].axhline(0, color="black")
ax[1].set(xlabel="Прогноз", ylabel="Факт минус прогноз")
plt.show()
display(
    pd.DataFrame({"факт": y_test, "прогноз": pred, "остаток": err}).loc[
        err.abs().nlargest(5).index
    ]
)
```

```text
SVR           44.941759
Lasso         44.955578
Ridge         44.998879
ElasticNet    45.017131
OLS           45.048200
Huber         45.051935
Polynomial    46.360769
KNN           47.588270
Boosting      47.652750
Forest        47.758606
Tree          51.416073
База          66.471147
dtype: float64
```

```text
Выбор SVR
MAE 41.58287431502587 RMSE 52.213188273123215 R² 0.4854399875564325
У 90% строк модуль ошибки не выше 84.92746594352876
```

![Результат 1](img/04_Regression-1.png)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>факт</th>
      <th>прогноз</th>
      <th>остаток</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>56</th>
      <td>52.0</td>
      <td>195.812170</td>
      <td>-143.812170</td>
    </tr>
    <tr>
      <th>77</th>
      <td>200.0</td>
      <td>85.446179</td>
      <td>114.553821</td>
    </tr>
    <tr>
      <th>9</th>
      <td>310.0</td>
      <td>198.935477</td>
      <td>111.064523</td>
    </tr>
    <tr>
      <th>211</th>
      <td>70.0</td>
      <td>176.967926</td>
      <td>-106.967926</td>
    </tr>
    <tr>
      <th>395</th>
      <td>258.0</td>
      <td>151.121146</td>
      <td>106.878854</td>
    </tr>
  </tbody>
</table>

### Вывод по опыту
У медианы MAE на фолдах около 66,47 единицы индекса. У SVR — 44,94, у Lasso — 44,96. При требовании объяснять прогноз коэффициентами разумно заранее задать допуск и рассмотреть Lasso. Здесь выбор сделан по минимальной MAE.

### Как читать графики
Под диагональю модель занижает ответ. Положительный остаток означает такое же занижение. Дуга на правом графике подсказывает проверить нелинейность, расширяющаяся воронка — неодинаковый разброс. Проверьте, где сконцентрированы крупные ошибки, и сравните с ценой ошибки в задаче. Не удаляйте неудобные строки из теста.
<a name="log"></a>

<a name="s14"></a>


## Скошенная положительная цель
Для цен с длинным правым хвостом log1p сжимает большие значения. Обратная expm1 возвращает единицы. TransformedTargetRegressor делает это внутри обучения, поэтому MAE при CV измеряется на исходной шкале. При y ≤ −1 log1p не определён. Обратное преобразование среднего логарифма может сместить прогноз среднего вниз. Этот опыт сравниваем только на train.

```python
# Оба опыта оцениваем в исходных единицах. Обратное преобразование выполняется внутри predict.
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_score

linear = make_pipeline(StandardScaler(), Ridge(alpha=10))
logged = TransformedTargetRegressor(regressor=linear, func=np.log1p, inverse_func=np.expm1)
for model in [linear, logged]:
    print(
        type(model).__name__,
        -cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
        ).mean(),
    )
```

```text
Pipeline 45.0604351940748
```

```text
TransformedTargetRegressor 45.932141614562376
```
