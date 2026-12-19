[← Все темы](../README.md) · [Ноутбук](../03_Classification.ipynb)

# Классификация · от базовой модели до порога

**Содержание**

- [Одинаковые условия для всех алгоритмов](#s1)
- [Logistic · линейная граница](#s2)
- [KNN · похожие объекты](#s3)
- [Tree · правила](#s4)
- [Forest · ансамбль деревьев](#s5)
- [SVM · нелинейная граница](#s6)
- [Bayes · вероятностная база](#s7)
- [Boosting · последовательные деревья](#s8)
- [Метрики и матрица ошибок](#s9)
- [Как выбрать порог без утечки](#s10)
- [Перенос на несколько классов](#s11)


**Цель** — категория. Здесь редкий класс 1 означает событие, которое нужно обнаружить. Для нескольких классов смотрите также раздел 2.5 отчёта. Все алгоритмы и метрики — sklearn, таблицы — pandas.

[Сравнение](#cv) · [Метрики](#metrics) · [Порог](#threshold)

<a name="cv"></a>

<a name="s1"></a>


## Одинаковые условия для всех алгоритмов
Генерируем независимые примеры, откладываем четверть. StratifiedKFold сохраняет пропорции классов. ParameterGrid перечисляет сочетания настроек. Сами обучаем модель на каждом фолде и записываем разброс оценок. У редкого класса должно хватать примеров на каждый фолд.

Создаём 900 примеров с известными ответами. Класс 1 встречается реже. Это похоже на задачу поиска брака, где большинство изделий исправны.

```python
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# Берём встроенный пример. Для своего файла подставьте таблицу без цели и отдельную серию ответов.
data, target = make_classification(
    # Задаём объём, размерность и количество информативных признаков искусственной задачи.
    n_samples=900, n_features=10, n_informative=6, weights=[0.85, 0.15], random_state=42
)
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    # Откладываем четверть примеров с сохранением долей положительного и отрицательного классов.
    data, target, stratify=target, test_size=0.25, random_state=42
)
# Каждый из четырёх фолдов сохраняет примерно те же пропорции классов.
cv = StratifiedKFold(4, shuffle=True, random_state=42)
```

Функция compare берёт одну модель и список настроек. Для каждой комбинации она несколько раз учится и проверяет себя на разных частях данных. В runs остаются результаты, чтобы позже сравнить все модели одной таблицей.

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

METRIC = "F1 macro"
def measure(actual, predicted):
    return f1_score(actual, predicted, average="macro")

# У массива нет iloc, поэтому даём строкам индексы pandas.
X_train, X_test = pd.DataFrame(X_train), pd.DataFrame(X_test)
y_train, y_test = pd.Series(y_train), pd.Series(y_test)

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

Начинаем с самого простого правила — всегда выбирать самый частый класс. Если сложная модель даёт такой же результат, стоит проверить признаки и обучение.

```python
# Базовая модель игнорирует признаки. Её результат показывает, что даёт одно знание распределения цели.
compare("База", DummyClassifier(strategy="most_frequent"), {})
print("Численность классов", np.bincount(y_train))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>{}</td>
      <td>0.4583</td>
      <td>0.0001</td>
    </tr>
  </tbody>
</table>

```text
Численность классов [571 104]
```

<a name="s2"></a>


## Logistic · линейная граница
Логистическая регрессия переводит линейную сумму в вероятность через сигмоиду. Удобна для быстрого старта, текста и интерпретации. После стандартизации коэффициент показывает изменение логарифма шансов на одно стандартное отклонение при фиксированных остальных полях. Малый C сильнее сжимает веса. balanced увеличивает цену ошибок редкого класса, может ухудшить точность положительных прогнозов. При предупреждении о сходимости проверьте масштаб и max_iter.

Представь, что каждый признак добавляет или отнимает баллы. Логистическая регрессия подбирает вес каждого признака и переводит сумму в вероятность класса 1. В этой ячейке проверяем, помогает ли дороже считать ошибки по редкому классу.

```python
# Сравниваем силу регуляризации и веса классов. Набор без весов оставляем контрольным.
compare(
    "Logistic",
    # Ограничиваем число итераций оптимизатора, а не количество объектов.
    LogisticRegression(max_iter=1500),
    # Сравниваем штрафы и два варианта цены ошибки, включая обратные частоты классов.
    {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
    # Стандартизируем поля внутри каждого фолда до обучения модели.
    scale=True,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>{'C': 10, 'class_weight': None}</td>
      <td>0.8511</td>
      <td>0.0055</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'C': 1, 'class_weight': None}</td>
      <td>0.8472</td>
      <td>0.0038</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'C': 0.1, 'class_weight': None}</td>
      <td>0.8032</td>
      <td>0.0349</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'C': 0.1, 'class_weight': 'balanced'}</td>
      <td>0.7704</td>
      <td>0.0143</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'C': 1, 'class_weight': 'balanced'}</td>
      <td>0.7682</td>
      <td>0.0168</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'C': 10, 'class_weight': 'balanced'}</td>
      <td>0.7672</td>
      <td>0.0180</td>
    </tr>
  </tbody>
</table>

<a name="s3"></a>


## KNN · похожие объекты
Класс выбирается голосами ближайших соседей. Подходит маленьким таблицам с осмысленной метрикой. Малое k чувствительно к шуму, большое размывает редкий класс. distance даёт больший вес ближним. p=1 — манхэттенское расстояние, p=2 — евклидово. Учитывайте размер самого маленького обучающего фолда. В высокой размерности расстояния становятся похожими.

Ищем похожие объекты с известными ответами. Если среди пяти ближайших соседей трое относятся к классу 1, при равном голосовании ответ будет 1. Вариант distance даёт больше голоса тем, кто ближе.

```python
# Проверяем, полезнее ли больший круг соседей и больший вес ближайших. Масштабируем до подсчёта расстояний.
compare(
    "KNN",
    KNeighborsClassifier(),
    # Меняем размер окрестности, способ взвешивания и метрику расстояния.
    {"n_neighbors": [5, 15], "weights": ["uniform", "distance"], "p": [1, 2]},
    # Стандартизируем поля внутри каждого фолда до обучения модели.
    scale=True,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>{'n_neighbors': 5, 'p': 2, 'weights': 'uniform'}</td>
      <td>0.8199</td>
      <td>0.0478</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'n_neighbors': 5, 'p': 2, 'weights': 'distance'}</td>
      <td>0.8199</td>
      <td>0.0478</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'n_neighbors': 5, 'p': 1, 'weights': 'uniform'}</td>
      <td>0.8175</td>
      <td>0.0443</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'n_neighbors': 5, 'p': 1, 'weights': 'distance'}</td>
      <td>0.8175</td>
      <td>0.0443</td>
    </tr>
    <tr>
      <th>7</th>
      <td>{'n_neighbors': 15, 'p': 2, 'weights': 'distan...</td>
      <td>0.7920</td>
      <td>0.0481</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'n_neighbors': 15, 'p': 1, 'weights': 'distan...</td>
      <td>0.7867</td>
      <td>0.0313</td>
    </tr>
    <tr>
      <th>6</th>
      <td>{'n_neighbors': 15, 'p': 2, 'weights': 'uniform'}</td>
      <td>0.7862</td>
      <td>0.0561</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'n_neighbors': 15, 'p': 1, 'weights': 'uniform'}</td>
      <td>0.7717</td>
      <td>0.0330</td>
    </tr>
  </tbody>
</table>

<a name="s4"></a>


## Tree · правила
Дерево выбирает порог, уменьшающий неоднородность дочерних узлов. Полезно, когда нужно объяснить решение цепочкой условий. max_depth ограничивает число уровней, min_samples_leaf защищает от листьев из единичных объектов. Глубокое дерево способно запомнить train. Масштаб не меняет порядок значений.

Дерево задаёт вопросы вроде «сумма больше 500?». Каждый ответ ведёт к следующему вопросу или к прогнозу. Ограничиваем число вопросов, чтобы дерево не запомнило отдельные примеры.

```python
# Проверяем глубину вместе с минимальным размером листа. Так ограничиваем правила для единичных строк.
compare(
    "Tree",
    DecisionTreeClassifier(random_state=42),
    # None снимает ограничение глубины, но минимальный размер листа продолжает действовать.
    {"max_depth": [3, 7, None], "min_samples_leaf": [2, 10]},
    # Оставляем исходные единицы признаков для алгоритма, которому не требуется нормировка.
    scale=False,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>{'max_depth': 7, 'min_samples_leaf': 2}</td>
      <td>0.7803</td>
      <td>0.0137</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'max_depth': None, 'min_samples_leaf': 2}</td>
      <td>0.7690</td>
      <td>0.0280</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'max_depth': 3, 'min_samples_leaf': 2}</td>
      <td>0.7648</td>
      <td>0.0237</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'max_depth': None, 'min_samples_leaf': 10}</td>
      <td>0.7534</td>
      <td>0.0250</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'max_depth': 7, 'min_samples_leaf': 10}</td>
      <td>0.7473</td>
      <td>0.0225</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'max_depth': 3, 'min_samples_leaf': 10}</td>
      <td>0.7386</td>
      <td>0.0244</td>
    </tr>
  </tbody>
</table>

<a name="s5"></a>


## Forest · ансамбль деревьев
Случайный лес усредняет вероятности деревьев, обученных на выборках с возвращением и случайных подмножествах признаков. Хороший ориентир для нелинейных таблиц. n_estimators повышает стабильность ценой времени и памяти. max_features управляет сходством деревьев. Встроенная важность может предпочитать признаки с большим числом порогов.

Обучаем много разных деревьев. Каждое оценивает вероятность события, затем лес усредняет эти оценки. Проверяем, сколько признаков стоит показывать дереву при выборе очередного вопроса.

```python
# Доли полей влияют на сходство деревьев. Фиксируем зерно, чтобы оно не менялось между вариантами.
compare(
    "Forest",
    # Фиксируем число деревьев и случайные выборы, пока меняем параметры разбиений.
    RandomForestClassifier(n_estimators=80, random_state=42),
    # При каждом разбиении рассматриваем корень из числа признаков или 70% их количества.
    {"max_features": ["sqrt", 0.7], "min_samples_leaf": [1, 5]},
    # Оставляем исходные единицы признаков для алгоритма, которому не требуется нормировка.
    scale=False,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>{'max_features': 'sqrt', 'min_samples_leaf': 1}</td>
      <td>0.8331</td>
      <td>0.0246</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'max_features': 0.7, 'min_samples_leaf': 1}</td>
      <td>0.8326</td>
      <td>0.0278</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'max_features': 0.7, 'min_samples_leaf': 5}</td>
      <td>0.8286</td>
      <td>0.0370</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'max_features': 'sqrt', 'min_samples_leaf': 5}</td>
      <td>0.8119</td>
      <td>0.0262</td>
    </tr>
  </tbody>
</table>

<a name="s6"></a>


## SVM · нелинейная граница
SVC ищет широкий зазор между классами, RBF-ядро позволяет извилистую границу. Большой C сильнее штрафует ошибки, большая gamma сужает область влияния каждой точки. Их настраивают совместно после масштабирования. Для ROC подходит decision_function. На больших выборках ядровый метод дорог, для разреженного текста рассмотрите LinearSVC.

Ищем границу между двумя классами. C задаёт, насколько дорого ошибиться на обучении. При большой gamma отдельная точка влияет лишь на небольшую область вокруг себя, и граница может стать слишком извилистой.

```python
# Размер штрафа и ширину ядра подбираем совместно на стандартизованных полях.
compare("SVM", SVC(), {"C": [0.5, 5, 50], "gamma": ["scale", 0.01, 0.1]}, scale=True)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>7</th>
      <td>{'C': 50, 'gamma': 0.01}</td>
      <td>0.8631</td>
      <td>0.0293</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'C': 5, 'gamma': 'scale'}</td>
      <td>0.8550</td>
      <td>0.0302</td>
    </tr>
    <tr>
      <th>5</th>
      <td>{'C': 5, 'gamma': 0.1}</td>
      <td>0.8550</td>
      <td>0.0302</td>
    </tr>
    <tr>
      <th>4</th>
      <td>{'C': 5, 'gamma': 0.01}</td>
      <td>0.8253</td>
      <td>0.0365</td>
    </tr>
    <tr>
      <th>6</th>
      <td>{'C': 50, 'gamma': 'scale'}</td>
      <td>0.8181</td>
      <td>0.0200</td>
    </tr>
    <tr>
      <th>8</th>
      <td>{'C': 50, 'gamma': 0.1}</td>
      <td>0.8181</td>
      <td>0.0200</td>
    </tr>
    <tr>
      <th>0</th>
      <td>{'C': 0.5, 'gamma': 'scale'}</td>
      <td>0.8009</td>
      <td>0.0605</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'C': 0.5, 'gamma': 0.1}</td>
      <td>0.8009</td>
      <td>0.0605</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'C': 0.5, 'gamma': 0.01}</td>
      <td>0.7543</td>
      <td>0.0455</td>
    </tr>
  </tbody>
</table>

<a name="s7"></a>


## Bayes · вероятностная база
GaussianNB оценивает среднее и дисперсию признаков в каждом классе и предполагает условную независимость. Быстро обучается на небольших данных. Коррелирующие признаки могут сделать вероятности излишне уверенными. var_smoothing стабилизирует почти постоянные столбцы. Для неотрицательных счётчиков слов используйте MultinomialNB.

Для каждого класса запоминаем, какие значения признаков ему свойственны. Если внутри класса поле почти постоянно, деление на очень маленькое число делает расчёт нестабильным. var_smoothing помогает этого избежать.

```python
# При почти постоянных полях пробуем два уровня добавки к дисперсии.
compare("Bayes", GaussianNB(), {"var_smoothing": [1e-9, 1e-5]}, scale=False)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>{'var_smoothing': 1e-09}</td>
      <td>0.7916</td>
      <td>0.042</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'var_smoothing': 1e-05}</td>
      <td>0.7916</td>
      <td>0.042</td>
    </tr>
  </tbody>
</table>

<a name="s8"></a>


## Boosting · последовательные деревья
Каждый этап приближает направление уменьшения функции потерь. Полезен для сложных сочетаний табличных признаков. Малый learning_rate обычно требует большего max_iter. Ограничивайте max_leaf_nodes и повышайте l2_regularization при переобучении. Гистограммная реализация умеет обрабатывать NaN, общий пример использует одну политику заполнения.

Первое дерево даёт грубый прогноз, следующие учатся его поправлять. learning_rate задаёт, какую часть каждой поправки добавить. При слишком маленьком шаге за 80 деревьев модель может не успеть обучиться.

```python
# Меньший шаг делает вклад очередного дерева слабее. Сравниваем настройки на тех же фолдах.
compare(
    "Boosting",
    # Ограничиваем обучение восемьюдесятью этапами добавления деревьев.
    HistGradientBoostingClassifier(max_iter=80, random_state=42),
    # Сравниваем силу каждого шага и предельное число листьев одного дерева.
    {"learning_rate": [0.05, 0.15], "max_leaf_nodes": [7, 15]},
    # Оставляем исходные единицы признаков для алгоритма, которому не требуется нормировка.
    scale=False,
)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Параметры</th>
      <th>F1 macro</th>
      <th>σ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>{'learning_rate': 0.05, 'max_leaf_nodes': 7}</td>
      <td>0.8613</td>
      <td>0.0273</td>
    </tr>
    <tr>
      <th>1</th>
      <td>{'learning_rate': 0.05, 'max_leaf_nodes': 15}</td>
      <td>0.8463</td>
      <td>0.0256</td>
    </tr>
    <tr>
      <th>3</th>
      <td>{'learning_rate': 0.15, 'max_leaf_nodes': 15}</td>
      <td>0.8422</td>
      <td>0.0186</td>
    </tr>
    <tr>
      <th>2</th>
      <td>{'learning_rate': 0.15, 'max_leaf_nodes': 7}</td>
      <td>0.8212</td>
      <td>0.0274</td>
    </tr>
  </tbody>
</table>

<a name="metrics"></a>

<a name="s9"></a>


## Метрики и матрица ошибок
Строки матрицы — истина, столбцы — прогноз. Для класса 1 precision = TP/(TP+FP) отвечает на вопрос, какая доля тревог оправдалась. Recall = TP/(TP+FN) показывает долю найденных событий. F1 — гармоническое среднее, падает при провале любой из двух величин. При дорогих пропусках смотрите recall или F2. Macro даёт равный вес каждому классу, weighted учитывает численность. Micro при одной метке на строку и полном наборе классов совпадает с accuracy. Balanced accuracy усредняет полноту по классам.

В таблице выбираем первую модель по среднему F1. На рисунке слева посмотри на клетки вне диагонали. Верхняя правая показывает ложные тревоги, нижняя левая — пропущенные события для меток 0 и 1.

```python
# Победителя выбираем по среднему F1 фолдов. К тесту применяем уже обученный Pipeline.
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

# Сортируем лучшие средние оценки семейств по убыванию F1.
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
print(classification_report(y_test, pred, zero_division=0))
print("Balanced accuracy", balanced_accuracy_score(y_test, pred))
# Выделяем отдельные оси для матрицы ошибок, ROC и PR.
fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
# Считаем ошибки по готовым меткам. Строки показывают истину, столбцы — ответ.
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax[0], colorbar=False)
# По баллам модели строим зависимость полноты от доли ложных тревог.
RocCurveDisplay.from_estimator(best, X_test, y_test, ax=ax[1], name="Модель")
# Показываем, какой точностью положительных прогнозов оплачивается рост полноты.
PrecisionRecallDisplay.from_estimator(best, X_test, y_test, ax=ax[2], name="Модель")
plt.show()
```

```text
SVM         0.863118
Boosting    0.861301
Logistic    0.851130
Forest      0.833144
KNN         0.819853
Bayes       0.791593
Tree        0.780298
База        0.458266
dtype: float64
```

```text
precision    recall  f1-score   support

           0       0.95      1.00      0.97       190
           1       1.00      0.71      0.83        35

    accuracy                           0.96       225
   macro avg       0.97      0.86      0.90       225
weighted avg       0.96      0.96      0.95       225

Balanced accuracy 0.8571428571428572
```

![Результат 1](img/03_Classification-1.png)

### Вывод по опыту
На этих данных SVM даёт macro F1 около 0,863 против 0,458 у константы. Бустинг набрал 0,861. При такой близости сравните разброс фолдов и время прогноза. По правилу максимума среднего выбираем SVM.

<a name="threshold"></a>

<a name="s10"></a>


## Как выбрать порог без утечки
ROC строится по TPR и FPR, PR показывает цену роста полноты в терминах precision. При редких событиях сравнивайте average precision с долей положительных. AUC не гарантирует калибровку вероятностей. Для отдельного опыта заранее фиксируем логистическую модель. cross_val_predict даёт каждой строке оценку от модели, которая её не видела. Последней паре precision и recall порог не соответствует. Для строгой оценки одновременного выбора модели и порога понадобится вложенная CV или свежая выборка.

Если модель дала вероятность 0,4, при пороге 0,5 ответ будет 0, а при пороге 0,3 станет 1. Пробуем разные границы на обучающих данных и смотрим, где лучше сочетание полноты и точности.

```python
# Для настройки порога получаем по одному независимому от собственной метки прогнозу на строку.
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve, f1_score

# Для опыта с порогом фиксируем одну модель и её предобработку.
model = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
# Для каждой строки получаем вероятность класса 1 от модели, обученной без этой строки.
oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
# Пересчитываем полноту и точность при разных порогах вероятности.
precision, recall, thresholds = precision_recall_curve(y_train, oof)
# Последняя точка PR-кривой не имеет порога. Исключим её при поиске максимума.
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
# argmax находит номер самого большого F1. Берём порог с таким номером. У последней точки порога нет.
threshold = thresholds[f1[:-1].argmax()]
# После выбора порога заново обучаем модель на всей обучающей части.
model.fit(X_train, y_train)
print("Порядок классов", model.classes_)
# Из двух столбцов вероятностей выбираем второй, соответствующий классу 1.
prob = model.predict_proba(X_test)[:, 1]
# Сравниваем стандартный порог с выбранным по обучающим прогнозам.
for t in [0.5, threshold]:
    print("Порог", round(t, 3), "F1 класса 1", round(f1_score(y_test, prob >= t), 3))
```

```text
Порядок классов [0 1]
Порог 0.5 F1 класса 1 0.73
Порог 0.451 F1 класса 1 0.719
```

<a name="s11"></a>


## Перенос на несколько классов
Для строковых ответов указывайте pos_label в бинарных метриках. В многоклассовой задаче используйте average='macro' или 'weighted'. Для roc_auc_score с multi_class='ovr' передайте матрицу вероятностей с суммой 1 по строкам в порядке классов. Если доступны только баллы, стройте отдельную бинарную кривую для каждого класса, как в Report_01. Не применяйте SMOTE до деления выборки. Ресемплинг допустим только внутри обучающего фолда.
