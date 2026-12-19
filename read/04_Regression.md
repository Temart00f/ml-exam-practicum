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
Выбираем MAE, если промах на 10 единиц примерно вдвое дороже промаха на 5. Тогда разумная константа — медиана. Для квадратичной ошибки базовой константой служит среднее. Здесь считаем MAE напрямую. Для повторов клиентов используем GroupKFold и передаём groups в split.

В каждой строке есть измерения и числовой ответ. Проверим, насколько точно по измерениям можно предсказать этот ответ. Ошибку будем считать в тех же единицах, что и сам ответ.

```python
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, KFold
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
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    # Для непрерывного ответа используем случайное деление без стратификации.
    data, target, test_size=0.2, random_state=42
)
# На каждом из пяти проходов пятая часть служит проверкой.
cv = KFold(5, shuffle=True, random_state=42)
```

Если одна настройка дала ошибки 30, 40 и 50 на трёх проверках, средняя ошибка равна 40. Функция делает то же на пяти частях и запоминает лучший вариант каждой модели.

```python
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score, mean_absolute_error
from time import perf_counter

def prepare_variant_folds(preprocessing):
    """Готовим вопросы и ответы отдельно для каждой части."""
    prepared = []
    for i, j in cv.split(X_train, y_train):
        # clone даёт чистую копию без медиан и средних прошлой проверки.
        base = clone(preprocessing)
        A = base.fit_transform(X_train.iloc[i], y_train.iloc[i])
        B = base.transform(X_train.iloc[j])
        prepared.append((A, B, y_train.iloc[i], y_train.iloc[j]))
    return prepared


def score_folds(model_factory, folds):
    """Каждый раз обучаем новую модель на A и проверяем на B."""
    scores = []
    for fold, (A, B, y_tr, y_va) in enumerate(folds, start=1):
        started = perf_counter()
        model = model_factory().fit(A, y_tr)
        elapsed = perf_counter() - started
        predicted = model.predict(B)
        scores.append({"Фолд": fold, METRIC: measure(y_va, predicted), "Fit, с": elapsed})
    return pd.DataFrame(scores).set_index("Фолд")


def summarize_folds(scores):
    """Среднее показывает качество, а σ — насколько оно меняется между проверками."""
    return {METRIC: scores[METRIC].mean(), "σ": scores[METRIC].std(ddof=0)}

METRIC = "MAE"
measure = mean_absolute_error

def make_variant_preprocessing(scale):
    # Для деревьев оставляем исходный масштаб чисел.
    scaler = StandardScaler() if scale else "passthrough"
    return Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", scaler)])


model_folds = {scale: prepare_variant_folds(make_variant_preprocessing(scale))
               for scale in [True, False]}
runs = {}


def compare(name, model, params, scale=False):
    # Для каждого сочетания настроек используем те же проверочные строки.
    rows = []
    for settings in ParameterGrid(params):
        scores = score_folds(lambda: clone(model).set_params(**settings), model_folds[scale])
        rows.append({"Параметры": settings, **summarize_folds(scores)})
    table = pd.DataFrame(rows).sort_values(METRIC, ascending=METRIC == "MAE", kind="stable")
    winner = table.iloc[0]
    # Пока сохраняем только настройки. На всех строках обучим победителя один раз.
    runs[name] = {METRIC: winner[METRIC], "scale": scale,
                  "model": clone(model).set_params(**winner["Параметры"])}
    display(table.round(4))

```

Всем назначаем одно число — медиану учебных ответов. Например, для 10, 12 и 200 это 12. Проверяем, насколько точнее можно предсказывать с помощью признаков.

```python
# Базовая модель игнорирует признаки. Её результат показывает, что даёт одно знание распределения цели.
compare("База", DummyRegressor(strategy="median"), {})
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>{}</td>
      <td>66.4711</td>
      <td>4.8025</td>
    </tr>
  </tbody>
</table>

<a name="s2"></a>


## OLS · линейная регрессия
Минимизирует сумму квадратов остатков. Начните с неё при приблизительно аддитивных эффектах. Коэффициент показывает изменение прогноза при увеличении признака на единицу и фиксированных остальных. Сильно связанные признаки делают отдельные веса нестабильными. Квадрат ошибки усиливает влияние крайних наблюдений.

Модель подбирает формулу вроде «цена = 50 + 3 × площадь». При увеличении площади на единицу прогноз вырастет на 3. В нашем примере полей больше, для каждого подбирается свой коэффициент.

```python
# У базовой линейной модели пустая сетка. Это один кандидат, который проходит все фолды.
compare("OLS", LinearRegression(), {}, scale=False)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>{}</td>
      <td>45.0482</td>
      <td>1.7725</td>
    </tr>
  </tbody>
</table>

<a name="s3"></a>


## Ridge · L2
К сумме квадратов добавляется штраф alpha за сумму квадратов весов. Это стабилизирует решение при коррелирующих полях. Чем больше alpha, тем сильнее сжатие. Масштабируем до обучения, иначе штраф по-разному действует на рубли и тысячи рублей.

Если два столбца почти повторяют друг друга, обычная регрессия может дать одному огромный плюс, а другому огромный минус. Ridge уменьшает такие коэффициенты. Силу ограничения выбираем по ошибке.

```python
# Проверяем несколько порядков силы L2. Более сильное сжатие может помочь при связанных признаках.
compare("Ridge", Ridge(), {"alpha": [0.01, 1, 10, 100, 1000]}, scale=True)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>{'alpha': 1}</td>
      <td>44.9989</td>
      <td>1.8079</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'alpha': 0.01}</td>
      <td>45.0475</td>
      <td>1.7729</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'alpha': 10}</td>
      <td>45.0604</td>
      <td>1.9512</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'alpha': 100}</td>
      <td>46.0474</td>
      <td>2.8687</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'alpha': 1000}</td>
      <td>55.2108</td>
      <td>4.9300</td>
    </tr>
  </tbody>
</table>

<a name="s4"></a>


## Lasso · L1
Штраф на абсолютные значения способен обнулить коэффициенты. Подходит для разреженного решения. Из похожих полей алгоритм может нестабильно выбирать одно. Проверяйте число ненулевых весов и сходимость. Слишком большая alpha оставит почти одну константу.

Lasso может сделать коэффициент ровно нулевым. Это означает, что при такой настройке модель перестала использовать данный столбец. Проверяем, не выросла ли из-за этого ошибка.

```python
# Расширяем лимит итераций для слабого штрафа. При сильном штрафе часть коэффициентов станет нулевой.
compare("Lasso", Lasso(max_iter=20000), {"alpha": [0.01, 0.1, 1, 5, 20]}, scale=True)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>{'alpha': 0.1}</td>
      <td>44.9556</td>
      <td>1.8367</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'alpha': 0.01}</td>
      <td>45.0404</td>
      <td>1.7787</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'alpha': 1}</td>
      <td>45.1358</td>
      <td>1.9912</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'alpha': 5}</td>
      <td>46.5690</td>
      <td>2.7785</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'alpha': 20}</td>
      <td>53.0989</td>
      <td>4.4491</td>
    </tr>
  </tbody>
</table>

<a name="s5"></a>


## ElasticNet · смешанный штраф
Для нескольких групп связанных переменных объединяем L1 и L2. l1_ratio у 1 приближает Lasso, у 0 усиливает долю L2. Совместно выбираем величину и состав штрафа. Значения alpha разных семейств напрямую несопоставимы.

ElasticNet сочетает два приёма. Часть коэффициентов можно занулить, остальные уменьшить. Пробуем разные пропорции этих двух ограничений.

```python
# В каждой точке сетки проверяем общую силу и долю L1.
compare(
    "ElasticNet",
    ElasticNet(max_iter=20000),
    # Перебираем общую силу штрафа и долю L1 независимо друг от друга.
    {"alpha": [0.1, 1, 5], "l1_ratio": [0.2, 0.8]},
    # Стандартизируем поля внутри каждого фолда до обучения модели.
    scale=True,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>{'alpha': 0.1, 'l1_ratio': 0.8}</td>
      <td>45.0171</td>
      <td>1.9130</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'alpha': 0.1, 'l1_ratio': 0.2}</td>
      <td>45.1546</td>
      <td>2.1086</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'alpha': 1, 'l1_ratio': 0.8}</td>
      <td>45.7906</td>
      <td>2.5583</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'alpha': 1, 'l1_ratio': 0.2}</td>
      <td>48.0683</td>
      <td>3.6898</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'alpha': 5, 'l1_ratio': 0.8}</td>
      <td>50.3896</td>
      <td>4.4549</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'alpha': 5, 'l1_ratio': 0.2}</td>
      <td>56.1937</td>
      <td>5.0241</td>
    </tr>
  </tbody>
</table>

<a name="s6"></a>


## Huber · устойчивое обучение
Вблизи нуля ошибка квадратичная, на больших остатках линейная. Уместно при редких экстремальных ответах. Чем меньше epsilon, тем раньше ослабляется вклад большого остатка. Ошибочные единицы и аномальные входные признаки всё равно проверяйте отдельно.

Если большинство ошибок около 5, а одна равна 500, обычная регрессия может слишком сильно подстроиться под одну строку. Huber уменьшает влияние таких больших ошибок.

```python
# Малый epsilon раньше ограничивает влияние большой ошибки на обучение.
compare("Huber", HuberRegressor(max_iter=1000), {"epsilon": [1.2, 1.5, 2]}, scale=True)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>{'epsilon': 2}</td>
      <td>45.0519</td>
      <td>1.7853</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'epsilon': 1.5}</td>
      <td>45.1838</td>
      <td>1.6465</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'epsilon': 1.2}</td>
      <td>45.3971</td>
      <td>1.4577</td>
    </tr>
  </tbody>
</table>

<a name="s7"></a>


## Polynomial · взаимодействия
Добавляем квадраты и попарные произведения, затем нормируем новые столбцы и используем Ridge. Подходит для плавного изгиба при малом числе входов. include_bias=False убирает дублирующую константу. Высокие степени быстро увеличивают число полей и риск плохой экстраполяции.

Для двух полей x и y модель дополнительно получит x², x·y и y². Например, произведение длины и ширины даёт площадь. Так модель может учитывать совместное действие двух признаков.

```python
# Префикс ridge__ адресует внутреннюю регрессию. Так меняем alpha у Ridge внутри вложенной цепочки.
compare(
    "Polynomial",
    # Добавляем квадраты и произведения, затем выравниваем шкалы новых полей.
    make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge()),
    # ridge__alpha меняет силу штрафа у шага Ridge внутри цепочки.
    {"ridge__alpha": [10, 100, 1000]},
    # Стандартизируем поля внутри каждого фолда до обучения модели.
    scale=True,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>{'ridge__alpha': 100}</td>
      <td>46.3608</td>
      <td>2.0183</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'ridge__alpha': 10}</td>
      <td>46.7298</td>
      <td>2.2563</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'ridge__alpha': 1000}</td>
      <td>54.5098</td>
      <td>4.1890</td>
    </tr>
  </tbody>
</table>

<a name="s8"></a>


## KNN · локальное среднее
Прогноз равен среднему соседних ответов. Малое k делает поверхность неровной, большое приближает её к общему среднему. Взвешивание по расстоянию подчёркивает ближайшие примеры. Вне диапазона известных ответов такой прогноз не выйдет.

Берём похожие случаи и усредняем их ответы. Если у трёх соседей значения 90, 100 и 110, прогноз при равных весах равен 100.

```python
# Проверяем, полезнее ли больший круг соседей и больший вес ближайших. Масштабируем до подсчёта расстояний.
compare(
    "KNN",
    KNeighborsRegressor(),
    # Сравниваем обычное среднее соседей со средним, взвешенным по расстоянию.
    {"n_neighbors": [5, 15, 35], "weights": ["uniform", "distance"]},
    # Стандартизируем поля внутри каждого фолда до обучения модели.
    scale=True,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>{'n_neighbors': 15, 'weights': 'distance'}</td>
      <td>47.5883</td>
      <td>4.0374</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'n_neighbors': 15, 'weights': 'uniform'}</td>
      <td>47.9985</td>
      <td>4.0620</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'n_neighbors': 35, 'weights': 'distance'}</td>
      <td>49.0221</td>
      <td>3.8567</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'n_neighbors': 5, 'weights': 'distance'}</td>
      <td>49.2674</td>
      <td>4.0646</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'n_neighbors': 5, 'weights': 'uniform'}</td>
      <td>49.4423</td>
      <td>4.0527</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'n_neighbors': 35, 'weights': 'uniform'}</td>
      <td>49.4847</td>
      <td>3.8604</td>
    </tr>
  </tbody>
</table>

<a name="s9"></a>


## SVR · коридор ошибки
Ошибки в пределах epsilon не штрафуются. Задайте его в единицах цели. C регулирует стоимость выхода из коридора, gamma — локальность RBF. Работает на умеренных объёмах. При изменении масштаба y подбирайте параметры повторно.

При epsilon=5 и правильном ответе 100 прогнозы от 95 до 105 не штрафуются. Проверяем, какую ширину такого интервала можно позволить без потери точности.

```python
# epsilon задаём в единицах индекса. Одновременно проверяем стоимость выхода за допустимый коридор.
compare(
    "SVR",
    SVR(),
    # Меняем стоимость ошибки, ширину допустимого коридора и локальность ядра.
    {"C": [10, 100, 500], "epsilon": [5, 15], "gamma": ["scale", 0.01]},
    # Стандартизируем поля внутри каждого фолда до обучения модели.
    scale=True,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>7</th>
      <td>{'C': 100, 'epsilon': 15, 'gamma': 0.01}</td>
      <td>44.9418</td>
      <td>1.9614</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'C': 100, 'epsilon': 5, 'gamma': 0.01}</td>
      <td>45.3289</td>
      <td>1.8706</td>
    </tr>
    <tr>
      <th>11</th>
      <td>{'C': 500, 'epsilon': 15, 'gamma': 0.01}</td>
      <td>45.4527</td>
      <td>1.9190</td>
    </tr>
    <tr>
      <th>9</th>
      <td>{'C': 500, 'epsilon': 5, 'gamma': 0.01}</td>
      <td>45.8799</td>
      <td>2.1759</td>
    </tr>
    <tr>
      <th>6</th>
      <td>{'C': 100, 'epsilon': 15, 'gamma': 'scale'}</td>
      <td>46.7417</td>
      <td>3.3052</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'C': 100, 'epsilon': 5, 'gamma': 'scale'}</td>
      <td>47.0914</td>
      <td>3.7566</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'C': 10, 'epsilon': 15, 'gamma': 'scale'}</td>
      <td>47.9858</td>
      <td>3.6775</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'C': 10, 'epsilon': 5, 'gamma': 'scale'}</td>
      <td>48.0281</td>
      <td>3.5893</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'C': 10, 'epsilon': 5, 'gamma': 0.01}</td>
      <td>49.4312</td>
      <td>3.8055</td>
    </tr>
    <tr>
      <th>10</th>
      <td>{'C': 500, 'epsilon': 15, 'gamma': 'scale'}</td>
      <td>49.9059</td>
      <td>3.7877</td>
    </tr>
    <tr>
      <th>8</th>
      <td>{'C': 500, 'epsilon': 5, 'gamma': 'scale'}</td>
      <td>50.1423</td>
      <td>3.9486</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'C': 10, 'epsilon': 15, 'gamma': 0.01}</td>
      <td>50.2048</td>
      <td>3.8655</td>
    </tr>
  </tbody>
</table>

<a name="s10"></a>


## Tree · сегменты
При squared_error дерево делит строки так, чтобы уменьшить сумму квадратов внутри листьев, и возвращает среднее в листе. При absolute_error прогнозирует медиану. Полезно для пороговых правил. Увеличение min_samples_leaf сглаживает прогноз.

Дерево делит примеры на группы по условиям. Для новой строки находим подходящую группу и берём среднее известных ответов в ней.

```python
# Проверяем глубину вместе с минимальным размером листа. Так ограничиваем правила для единичных строк.
compare(
    "Tree",
    DecisionTreeRegressor(random_state=42),
    # Ограничиваем глубину и минимальное число наблюдений для оценки среднего листа.
    {"max_depth": [3, 6], "min_samples_leaf": [5, 20]},
    # Оставляем исходные единицы признаков для алгоритма, которому не требуется нормировка.
    scale=False,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>{'max_depth': 6, 'min_samples_leaf': 20}</td>
      <td>51.4161</td>
      <td>3.1186</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'max_depth': 3, 'min_samples_leaf': 20}</td>
      <td>51.8003</td>
      <td>3.1792</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'max_depth': 3, 'min_samples_leaf': 5}</td>
      <td>52.6609</td>
      <td>4.5711</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'max_depth': 6, 'min_samples_leaf': 5}</td>
      <td>55.2180</td>
      <td>4.6819</td>
    </tr>
  </tbody>
</table>

<a name="s11"></a>


## Forest · усреднение
Лес усредняет деревья и уменьшает разброс единичного дерева. Подходит при взаимодействиях без явной формулы. Ограничивайте размер листьев, меняйте долю признаков. В задачах с растущим временным трендом лес слабо экстраполирует за известный диапазон.

Если три дерева дали прогнозы 80, 100 и 120, лес вернёт 100. Проверяем, как меняется ошибка при разном размере конечных групп.

```python
# Доли полей влияют на сходство деревьев. Фиксируем зерно, чтобы оно не менялось между вариантами.
compare(
    "Forest",
    RandomForestRegressor(n_estimators=70, random_state=42),
    # Для вещественного max_features единица означает все признаки, а не один столбец.
    {"min_samples_leaf": [2, 10], "max_features": [0.6, 1.0]},
    # Оставляем исходные единицы признаков для алгоритма, которому не требуется нормировка.
    scale=False,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>{'max_features': 1.0, 'min_samples_leaf': 10}</td>
      <td>47.7586</td>
      <td>2.9889</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'max_features': 0.6, 'min_samples_leaf': 2}</td>
      <td>47.8529</td>
      <td>3.3015</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'max_features': 0.6, 'min_samples_leaf': 10}</td>
      <td>47.8772</td>
      <td>3.3015</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'max_features': 1.0, 'min_samples_leaf': 2}</td>
      <td>48.4538</td>
      <td>2.5341</td>
    </tr>
  </tbody>
</table>

<a name="s12"></a>


## Boosting · исправление ошибок
При квадратичной потере следующее дерево приближает остатки предыдущей суммы. Небольшие деревья и малый шаг снижают риск переобучения. Подбирайте learning_rate вместе с n_estimators. Для асимметричной стоимости ошибки рассмотрите loss='quantile' и нужный квантиль alpha.

Если первая модель дала 80 вместо 100, осталась ошибка 20. Следующее дерево учится предсказывать такие поправки. При шаге 0,1 от поправки 20 добавится только 2.

```python
# Меньший шаг делает вклад очередного дерева слабее. Сравниваем настройки на тех же фолдах.
compare(
    "Boosting",
    # Ограничиваем каждое дерево двумя уровнями разбиений.
    GradientBoostingRegressor(max_depth=2, random_state=42),
    # Подбираем совместно размер шага и число последовательных деревьев.
    {"learning_rate": [0.03, 0.1], "n_estimators": [50, 120]},
    # Оставляем исходные единицы признаков для алгоритма, которому не требуется нормировка.
    scale=False,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>MAE</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>{'learning_rate': 0.1, 'n_estimators': 120}</td>
      <td>47.6528</td>
      <td>4.0005</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'learning_rate': 0.03, 'n_estimators': 120}</td>
      <td>48.2338</td>
      <td>3.7187</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'learning_rate': 0.1, 'n_estimators': 50}</td>
      <td>48.2850</td>
      <td>4.2293</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'learning_rate': 0.03, 'n_estimators': 50}</td>
      <td>51.5224</td>
      <td>3.8958</td>
    </tr>
  </tbody>
</table>

<a name="diag"></a>

<a name="s13"></a>


## Оценка и диагностика
MAE — средний модуль ошибки, RMSE возвращает корень из среднего квадрата в единицы цели и сильнее реагирует на крупные ошибки. R² = 1 − SSE/SST сравнивает с константой, равной среднему проверяемого y. Может быть отрицательным. Это не процент правильных прогнозов. MAPE делит на фактическое значение и становится ненадёжной около нуля. sklearn возвращает долю, для процентов умножьте на 100.

На первом графике точка под диагональю означает заниженный прогноз. На втором тот же случай окажется выше нуля, потому что из факта вычитаем прогноз. В конце выводим пять самых крупных промахов.

```python
# Меняем знак ошибки перед сортировкой. Первая строка соответствует минимальной MAE.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Убираем минус у ошибки и сортируем от наименьшей MAE к наибольшей.
scores = pd.Series({name: row[METRIC] for name, row in runs.items()})
scores = scores.sort_values(ascending=METRIC == "MAE")
display(scores)
winner = runs[scores.index[0]]
# Повторяем подготовку на всех учебных строках с выбранными настройками.
final_pipeline = Pipeline([
    ("variant", make_variant_preprocessing(winner["scale"])),
    ("model", winner["model"]),
])
best = final_pipeline.fit(X_train, y_train)
pred = best.predict(X_test)
# Например, при факте 100 и прогнозе 80 получим +20. Значит, прогноз занизил ответ на 20.
err = y_test - pred
print("Выбор", scores.index[0])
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
print("У 90% строк модуль ошибки не выше", err.abs().quantile(0.9))
# Рядом показываем соответствие факту и структуру остатков.
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
# Прозрачность помогает увидеть места скопления точек.
ax[0].scatter(y_test, pred, alpha=0.6)
# На диагонали прогноз равен фактическому значению.
ax[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--")
ax[0].set(xlabel="Факт", ylabel="Прогноз")
# Ищем зависимость знака и разброса ошибки от величины прогноза.
ax[1].scatter(pred, err, alpha=0.6)
# Нулевая линия разделяет случаи завышения и занижения.
ax[1].axhline(0, color="black")
ax[1].set(xlabel="Прогноз", ylabel="Факт минус прогноз")
plt.show()
display(
    # Сохраняем исходные индексы для поиска объектов с наибольшей ошибкой.
    pd.DataFrame({"факт": y_test, "прогноз": pred, "остаток": err}).loc[
        # Находим индексы пяти самых больших отклонений независимо от знака.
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

Сравниваем обучение на исходных числах и на их логарифмах. Логарифм сближает очень большие значения. Перед подсчётом ошибки возвращаем прогнозы к исходным единицам.

```python
# Оба опыта оцениваем в исходных единицах. Обратное преобразование выполняется внутри predict.
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_score

# Фиксируем одну цепочку, чтобы менять только способ преобразования ответа.
linear = make_pipeline(StandardScaler(), Ridge(alpha=10))
# Перед обучением вычисляем log(1+y), а после прогноза возвращаем исходные единицы.
logged = TransformedTargetRegressor(regressor=linear, func=np.log1p, inverse_func=np.expm1)
for model in [linear, logged]:
    print(
        type(model).__name__,
        # Меняем знак среднего результата CV, чтобы показать положительную MAE.
        -cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
        ).mean(),
    )
```

```text
Pipeline
```

```text
45.0604351940748
TransformedTargetRegressor 45.932141614562376
```
