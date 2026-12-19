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
Генерируем независимые примеры, откладываем четверть. StratifiedKFold сохраняет пропорции классов. GridSearchCV перебирает все сочетания. Двойное подчёркивание связывает имя шага с параметром. refit=True по умолчанию переобучает лучшую конфигурацию на всём train. std — разброс по фолдам. У редкого класса должно хватать примеров на каждый фолд.

```python
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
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
# Все четыре объекта получаем одним вызовом. Так строки и ответы перемешиваются вместе.
X_train, X_test, y_train, y_test = train_test_split(
    # Откладываем четверть примеров с сохранением долей положительного и отрицательного классов.
    data, target, stratify=target, test_size=0.25, random_state=42
)
# Каждый из четырёх фолдов сохраняет примерно те же пропорции классов.
cv = StratifiedKFold(4, shuffle=True, random_state=42)
```

```python
runs = {}


def build_pipeline(model, scale):
    """Собирает преобразования заново для каждой конфигурации."""
    # Деревья используют порядок значений. Для них оставляем шаг масштаба пустым.
    scaler = StandardScaler() if scale else "passthrough"
    return Pipeline(
        # Медианы и параметры масштаба запоминаются до обучения последней модели.
        [("fill", SimpleImputer(strategy="median")), ("scale", scaler), ("clf", model)]
    )


def compare(name, model, params, scale=False):
    """Подбирает настройки на train и сохраняет лучший вариант для итоговой таблицы."""
    # Создаём независимую цепочку для следующего кандидата.
    pipeline = build_pipeline(model, scale)
    # Например, max_depth превращается в clf__max_depth. clf — имя последнего шага.
    grid = {"clf__" + param: values for param, values in params.items()}
    # При ошибке обучения прерываем поиск, чтобы сразу увидеть проблемную настройку.
    search = GridSearchCV(pipeline, grid, cv=cv, scoring="f1_macro", error_score="raise")
    # Обучение видит только train. Преобразования оцениваются заново внутри каждого фолда.
    search.fit(X_train, y_train)
    # Сохраняем весь результат поиска для доступа к параметрам, оценкам и модели.
    runs[name] = search
    # Среднее сравниваем вместе с разбросом на разных фолдах.
    index = search.best_index_
    print(name, "Macro F1", round(search.best_score_, 4), search.best_params_)
    print("Разброс", round(search.cv_results_["std_test_score"][index], 4))
```

```python
# Базовая модель игнорирует признаки. Её результат показывает, что даёт одно знание распределения цели.
compare("База", DummyClassifier(strategy="most_frequent"), {})
print("Численность классов", np.bincount(y_train))
```

```text
База Macro F1 0.4583 {}
Разброс 0.0001
Численность классов [571 104]
```

<a name="s2"></a>


## Logistic · линейная граница
Логистическая регрессия переводит линейную сумму в вероятность через сигмоиду. Удобна для быстрого старта, текста и интерпретации. После стандартизации коэффициент показывает изменение логарифма шансов на одно стандартное отклонение при фиксированных остальных полях. Малый C сильнее сжимает веса. balanced увеличивает цену ошибок редкого класса, может ухудшить точность положительных прогнозов. При предупреждении о сходимости проверьте масштаб и max_iter.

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

```text
Logistic Macro F1 0.8511 {'clf__C': 10, 'clf__class_weight': None}
Разброс 0.0055
```

<a name="s3"></a>


## KNN · похожие объекты
Класс выбирается голосами ближайших соседей. Подходит маленьким таблицам с осмысленной метрикой. Малое k чувствительно к шуму, большое размывает редкий класс. distance даёт больший вес ближним. p=1 — манхэттенское расстояние, p=2 — евклидово. Учитывайте размер самого маленького обучающего фолда. В высокой размерности расстояния становятся похожими.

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

```text
KNN Macro F1 0.8199 {'clf__n_neighbors': 5, 'clf__p': 2, 'clf__weights': 'uniform'}
Разброс 0.0478
```

<a name="s4"></a>


## Tree · правила
Дерево выбирает порог, уменьшающий неоднородность дочерних узлов. Полезно, когда нужно объяснить решение цепочкой условий. max_depth ограничивает число уровней, min_samples_leaf защищает от листьев из единичных объектов. Глубокое дерево способно запомнить train. Масштаб не меняет порядок значений.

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

```text
Tree Macro F1 0.7803 {'clf__max_depth': 7, 'clf__min_samples_leaf': 2}
Разброс 0.0137
```

<a name="s5"></a>


## Forest · ансамбль деревьев
Случайный лес усредняет вероятности деревьев, обученных на выборках с возвращением и случайных подмножествах признаков. Хороший ориентир для нелинейных таблиц. n_estimators повышает стабильность ценой времени и памяти. max_features управляет сходством деревьев. Встроенная важность может предпочитать признаки с большим числом порогов.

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

```text
Forest Macro F1 0.8331 {'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1}
Разброс 0.0246
```

<a name="s6"></a>


## SVM · нелинейная граница
SVC ищет широкий зазор между классами, RBF-ядро позволяет извилистую границу. Большой C сильнее штрафует ошибки, большая gamma сужает область влияния каждой точки. Их настраивают совместно после масштабирования. Для ROC подходит decision_function. На больших выборках ядровый метод дорог, для разреженного текста рассмотрите LinearSVC.

```python
# Размер штрафа и ширину ядра подбираем совместно на стандартизованных полях.
compare("SVM", SVC(), {"C": [0.5, 5, 50], "gamma": ["scale", 0.01, 0.1]}, scale=True)
```

```text
SVM Macro F1 0.8631 {'clf__C': 50, 'clf__gamma': 0.01}
Разброс 0.0293
```

<a name="s7"></a>


## Bayes · вероятностная база
GaussianNB оценивает среднее и дисперсию признаков в каждом классе и предполагает условную независимость. Быстро обучается на небольших данных. Коррелирующие признаки могут сделать вероятности излишне уверенными. var_smoothing стабилизирует почти постоянные столбцы. Для неотрицательных счётчиков слов используйте MultinomialNB.

```python
# При почти постоянных полях пробуем два уровня добавки к дисперсии.
compare("Bayes", GaussianNB(), {"var_smoothing": [1e-9, 1e-5]}, scale=False)
```

```text
Bayes Macro F1 0.7916 {'clf__var_smoothing': 1e-09}
Разброс 0.042
```

<a name="s8"></a>


## Boosting · последовательные деревья
Каждый этап приближает направление уменьшения функции потерь. Полезен для сложных сочетаний табличных признаков. Малый learning_rate обычно требует большего max_iter. Ограничивайте max_leaf_nodes и повышайте l2_regularization при переобучении. Гистограммная реализация умеет обрабатывать NaN, общий пример использует одну политику заполнения.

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

```text
Boosting Macro F1 0.8613 {'clf__learning_rate': 0.05, 'clf__max_leaf_nodes': 7}
Разброс 0.0273
```

<a name="metrics"></a>

<a name="s9"></a>


## Метрики и матрица ошибок
Строки матрицы — истина, столбцы — прогноз. Для класса 1 precision = TP/(TP+FP) отвечает на вопрос, какая доля тревог оправдалась. Recall = TP/(TP+FN) показывает долю найденных событий. F1 — гармоническое среднее, падает при провале любой из двух величин. При дорогих пропусках смотрите recall или F2. Macro даёт равный вес каждому классу, weighted учитывает численность. Micro при одной метке на строку и полном наборе классов совпадает с accuracy. Balanced accuracy усредняет полноту по классам.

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
scores = pd.Series({k: r.best_score_ for k, r in runs.items()}).sort_values(ascending=False)
display(scores)
# По имени первой строки извлекаем уже обученную модель победителя.
best = runs[scores.index[0]].best_estimator_
# Применяем сохранённые преобразования и получаем один ответ на строку теста.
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
# Находим позицию максимума F1 без последней точки и берём порог с тем же индексом.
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
