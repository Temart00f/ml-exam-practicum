[← Все темы](../README.md) · [Ноутбук](../07_Models.ipynb)

# Практикум · редкий класс, настройка и разбор ошибок

**Содержание**

- [1. Первичный анализ и наивная модель](#s1)
- [2. Сравнение моделей на одинаковых фолдах](#s2)
- [3. Optuna, обычная сетка и случайный поиск](#s3)
- [4. Порог, стоимость и калибровка](#s4)
- [5. Gain, Lift и ограничение на число проверок](#s5)


**Условие.** Сервис проверяет заявки. Класс 1 — заявка с нарушением. Пропущенное нарушение стоит 10 условных единиц, лишняя проверка стоит 1. Требуется выбрать модель, обосновать порог и объяснить ошибки. Для другого задания замените стоимость и смысл положительного класса.

Структура соответствует практикуму Pracs5. Сначала фиксируем метрики, затем создаём модели через функцию, проверяем одинаковые фолды и только после выбора открываем тест. Здесь sklearn отвечает за модели и метрики, Optuna за поиск, XGBoost за бустинг.

<a name="s1"></a>


## 1. Первичный анализ и наивная модель

Из ста заявок примерно девять содержат нарушение. Если всегда отвечать «всё в порядке», можно получить около 91% правильных ответов и при этом пропустить каждое нарушение.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.dummy import DummyClassifier

SEED = 42
X, y = make_classification(
    n_samples=1200,
    n_features=8,
    # Пять признаков участвуют в формировании сигнала напрямую.
    n_informative=5,
    # Задаём приблизительные доли классов до случайного шума в метках.
    weights=[0.91, 0.09],
    # Увеличиваем разделение центров классов в искусственных данных.
    class_sep=1.1,
    random_state=SEED,
)
# Создаём по одному именованному столбцу для каждого входа.
df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
df["class"] = y
# Первые две переменные получат таблицы признаков, последние две — правильные ответы к ним.
X_train, X_test, y_train, y_test = train_test_split(
    # Убираем правильный ответ из таблицы, которую увидит классификатор.
    df.drop(columns="class"),
    df["class"],
    # Откладываем четверть заявок для однократной итоговой проверки.
    test_size=0.25,
    # Сохраняем долю редких нарушений в обеих частях.
    stratify=df["class"],
    random_state=SEED,
)
display(y_train.value_counts(normalize=True).mul(100).round(2))
```

```text
class
0    90.44
1     9.56
Name: proportion, dtype: float64
```

Допустим, пропустили два нарушения и зря проверили три заявки. Одна пропущенная ошибка стоит 10, одна лишняя проверка — 1. Общая стоимость равна 2 × 10 + 3 = 23. Это и считает поле «Стоимость».

```python
def scores_p(actual, predicted):
    """Метрики именно для опасного класса. Здесь это 1, для строк укажите свою метку."""
    # labels фиксирует порядок даже при отсутствии положительных прогнозов.
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        # Из всех реальных нарушений считаем долю найденных.
        "Recall p": recall_score(actual, predicted, zero_division=0),
        # Из всех тревог считаем долю подтверждённых. При отсутствии тревог возвращаем ноль.
        "Precision p": precision_score(actual, predicted, zero_division=0),
        # Объединяем precision и recall гармоническим средним для класса 1.
        "F1 p": f1_score(actual, predicted, zero_division=0),
        "FN": fn,
        "FP": fp,
        # По условию пропуск обходится в десять раз дороже ложной тревоги.
        "Стоимость": 10 * fn + fp,
    }


# Базовая модель всегда отвечает наиболее частым классом.
dummy = DummyClassifier(strategy="most_frequent")
# Частоты классов определяем по обучающим меткам.
dummy.fit(X_train, y_train)
print("Accuracy константы на train:", dummy.score(X_train, y_train))
display(pd.Series(scores_p(y_train, dummy.predict(X_train)), name="База").to_frame())
```

```text
Accuracy константы на train: 0.9044444444444445
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>База</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Recall p</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>Precision p</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>F1 p</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>FN</th>
      <td>86.0</td>
    </tr>
    <tr>
      <th>FP</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>Стоимость</th>
      <td>860.0</td>
    </tr>
  </tbody>
</table>

### Вывод
Константа правильно отвечает примерно в девяти случаях из десяти, но пропускает все нарушения. При ограниченном бюджете проверок сравниваем качество ранжирования по Average Precision (AP). После выбора модели ищем порог по стоимости. Если задание требует минимальной полноты, сначала оставьте допустимые пороги и среди них выберите наибольшую precision.

<a name="s2"></a>


## 2. Сравнение моделей на одинаковых фолдах

Функция make_classifier работает как выбор модели по короткому имени. Например, RF означает случайный лес. Словарь params хранит его настройки. Функция только создаёт модель, обучение произойдёт дальше.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier


def make_classifier(name, params):
    """Создаёт новый классификатор с настройками одного опыта."""
    if name == "LR":
        # Масштаб должен обучаться заново внутри каждого фолда.
        return make_pipeline(
            # Сначала нормируем признаки, затем передаём выбранные настройки через распаковку словаря.
            StandardScaler(), LogisticRegression(max_iter=1500, random_state=SEED, **params)
        )
    if name == "RF":
        # Число деревьев фиксируем, остальные настройки приходят из params.
        return RandomForestClassifier(n_estimators=80, random_state=SEED, n_jobs=2, **params)
    if name == "XGB":
        return XGBClassifier(
            # logloss задаёт внутреннюю метрику бустинга. Сравнение моделей ниже идёт по AP.
            n_estimators=80, random_state=SEED, n_jobs=2, eval_metric="logloss", **params
        )
    raise ValueError(f"Неизвестная модель {name}")


# Сохраняем позиции один раз. Каждый алгоритм встретит те же проверочные заявки.
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
# Сохраняем пары индексов, чтобы все модели проверялись на одних и тех же заявках.
folds = list(cv.split(X_train, y_train))
```

Делим заявки на четыре части. Обучаемся на трёх и проверяем на оставшейся, пока каждая часть не побывает проверочной. AP показывает, насколько хорошо нарушения поднимаются в начало списка. Сравниваем средний AP и то, как сильно он меняется от проверки к проверке.

```python
def score_folds(model_factory, folds):
    """Возвращает показатели обучения и проверки отдельно для каждого фолда."""
    rows = []
    # Нумеруем фолды с единицы и извлекаем позиции обеих частей.
    for number, (train_idx, valid_idx) in enumerate(folds, 1):
        # В индексах DataFrame после split есть разрывы. iloc обращается по позиции.
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[valid_idx]
        # Теми же позициями выбираем ответы, сохраняя соответствие строк.
        y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[valid_idx]
        # Скобки создают новую модель. Она ещё ничего не знает о предыдущих проверках.
        model = model_factory()
        # Обучаемся только на текущей обучающей части.
        model.fit(X_tr, y_tr)
        # В этой задаче classes_ = [0,1]. Для строк проверьте номер нужного класса.
        prob = model.predict_proba(X_va)[:, 1]
        rows.append(
            {
                "Фолд": number,
                # AP на знакомых данных служит ориентиром для диагностики переобучения.
                "AP train": average_precision_score(y_tr, model.predict_proba(X_tr)[:, 1]),
                # AP на отложенных строках оценивает ранжирование без выбора порога.
                "AP valid": average_precision_score(y_va, prob),
                # Превращаем вероятности в решения и добавляем все поля словаря метрик.
                **scores_p(y_va, prob >= 0.5),
            }
        )
    return pd.DataFrame(rows)


def summarize_folds(scores):
    """Показывает среднее, разброс и разрыв между обучением и валидацией."""
    return pd.Series(
        {
            # Усредняем оценки качества по проверочным частям.
            "AP": scores["AP valid"].mean(),
            # Измеряем изменчивость результата между фолдами.
            "std": scores["AP valid"].std(),
            # Большой положительный разрыв указывает на возможное переобучение.
            "разрыв": (scores["AP train"] - scores["AP valid"]).mean(),
            # Усредняем суммарную стоимость ошибок одного фолда.
            "средняя цена": scores["Стоимость"].mean(),
        }
    )


variants = {
    "LR": ("LR", {}),
    # Повышаем вес редкого класса пропорционально обратной частоте.
    "LR с весами": ("LR", {"class_weight": "balanced"}),
    # Запрещаем листья, построенные менее чем по трём объектам.
    "RF": ("RF", {"min_samples_leaf": 3}),
    # Ограничиваем сложность деревьев и вклад каждого шага бустинга.
    "XGB": ("XGB", {"max_depth": 3, "learning_rate": 0.1}),
}
results = {}
# Разделяем подпись эксперимента, имя алгоритма и его настройки.
for label, (name, params) in variants.items():
    # lambda откладывает создание модели. Внутри score_folds она будет создаваться заново для каждой проверки.
    scores = score_folds(lambda: make_classifier(name, params), folds)
    # Сохраняем сводку по названию варианта для последующего сравнения.
    results[label] = summarize_folds(scores)
display(pd.DataFrame(results).T.sort_values("AP", ascending=False).round(3))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>AP</th>
      <th>std</th>
      <th>разрыв</th>
      <th>средняя цена</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>XGB</th>
      <td>0.810</td>
      <td>0.062</td>
      <td>0.167</td>
      <td>83.00</td>
    </tr>
    <tr>
      <th>RF</th>
      <td>0.808</td>
      <td>0.048</td>
      <td>0.163</td>
      <td>77.75</td>
    </tr>
    <tr>
      <th>LR</th>
      <td>0.660</td>
      <td>0.119</td>
      <td>0.006</td>
      <td>132.00</td>
    </tr>
    <tr>
      <th>LR с весами</th>
      <td>0.599</td>
      <td>0.067</td>
      <td>0.004</td>
      <td>89.50</td>
    </tr>
  </tbody>
</table>

### Диагностика модели
Большой разрыв при высоком AP train подсказывает ограничить глубину или увеличить размер листа. Низкое качество на обеих частях относительно нужного уровня подсказывает добавить признаки или ослабить регуляризацию. Большая std требует проверить состав фолдов и количество событий. Сравните LR с весами и без. Веса меняют обучение, а порог меняет решение по готовому баллу. Эти способы могут дать разные результаты.

<a name="s3"></a>


## 3. Optuna, обычная сетка и случайный поиск
GridSearchCV удобен для нескольких известных комбинаций. RandomizedSearchCV подходит для большого пространства с фиксированным бюджетом. Optuna позволяет задать разные параметры разных моделей и опираться на предыдущие результаты. Здесь показываем восемь проб на семейство. При малом бюджете обязательно оставляем исходную конфигурацию.

Вместо ручного перечисления всех настроек задаём допустимые границы. Например, для леса Optuna может предложить оставить в каждом листе минимум 3 объекта, а в следующей попытке — 8.

```python
# Убираем служебные сообщения каждой пробы. Параметры и итоговые метрики останутся в study.
import optuna

# Показываем предупреждения и ошибки, пропуская служебный журнал проб.
optuna.logging.set_verbosity(optuna.logging.WARNING)
# Устанавливаем отдельный бюджет проб для каждого семейства.
N_TRIALS = 8


def suggest_parameters(name, trial):
    """Логарифмический шаг для масштабов, целые значения для размеров дерева."""
    if name == "LR":
        return {
            # Ищем силу регуляризации по порядкам величины, а не с равномерным шагом.
            "C": trial.suggest_float("C", 0.01, 30, log=True),
            # Даём поиску выбор между одинаковыми и сбалансированными весами.
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if name == "RF":
        return {
            # Подбираем минимальное число примеров в листе леса.
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            # Ограничиваем диапазон глубины деревьев леса.
            "max_depth": trial.suggest_int("max_depth", 3, 14),
        }
    if name == "XGB":
        return {
            # Для последовательного бустинга проверяем более мелкие деревья.
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            # Настраиваем долю вклада очередного дерева на логарифмической шкале.
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
        }
    raise ValueError(name)
```

Одна попытка — это один набор настроек и четыре проверки на разных частях данных. Функция возвращает среднее качество. Optuna получает восемь попыток на каждую модель. В таблицу также добавляем прежние результаты на случай, если подбор не помог.

```python
def tune_pair(name):
    """Максимизирует средний AP на фиксированных фолдах."""

    def objective(trial):
        # Получаем параметры только того семейства, которое сейчас настраиваем.
        params = suggest_parameters(name, trial)
        # lambda откладывает создание модели. Внутри score_folds она будет создаваться заново для каждой проверки.
        scores = score_folds(lambda: make_classifier(name, params), folds)
        # В историю заносим и разброс. Целевая функция возвращает одно число.
        trial.set_user_attr("std", float(scores["AP valid"].std()))
        # Передаём поиску одно число для сравнения конфигураций.
        return scores["AP valid"].mean()

    study = optuna.create_study(
        # Более высокий AP означает лучшее ранжирование.
        direction="maximize",
        # Первые четыре пробы случайны, затем TPE учитывает предыдущие результаты.
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4),
    )
    # Вызываем целевую функцию в пределах заданного бюджета.
    study.optimize(objective, n_trials=N_TRIALS)
    # Возвращаем историю проб вместе с лучшей конфигурацией.
    return study


# Запускаем отдельный поиск для каждого семейства моделей.
studies = {name: tune_pair(name) for name in ["LR", "RF", "XGB"]}
# В общей таблице сохраняем и базовые модели. Плохой подбор не должен вытеснить хороший исходный вариант.
summary = [
    # Переносим исходные настройки и их оценки в общую таблицу сравнения.
    (label, name, params, results[label]["AP"]) for label, (name, params) in variants.items()
]
for name, study in studies.items():
    # Дописываем лучшую пробу соответствующего алгоритма.
    summary.append((name + " Optuna", name, study.best_params, study.best_value))
table = pd.DataFrame(summary, columns=["Опыт", "Модель", "Настройки", "AP"]).sort_values(
    # Первой ставим конфигурацию с максимальным средним AP.
    "AP", ascending=False
)
display(table)
# Извлекаем строку победителя по позиции после сортировки.
winner = table.iloc[0]
# Создаём модель с найденными параметрами для подбора порога.
best = make_classifier(winner["Модель"], winner["Настройки"])
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Опыт</th>
      <th>Модель</th>
      <th>Настройки</th>
      <th>AP</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>6</th>
      <td>XGB Optuna</td>
      <td>XGB</td>
      <td>{'max_depth': 4, 'learning_rate': 0.0926312056...</td>
      <td>0.812499</td>
    </tr>
    <tr>
      <th>3</th>
      <td>XGB</td>
      <td>XGB</td>
      <td>{'max_depth': 3, 'learning_rate': 0.1}</td>
      <td>0.810184</td>
    </tr>
    <tr>
      <th>2</th>
      <td>RF</td>
      <td>RF</td>
      <td>{'min_samples_leaf': 3}</td>
      <td>0.807872</td>
    </tr>
    <tr>
      <th>5</th>
      <td>RF Optuna</td>
      <td>RF</td>
      <td>{'min_samples_leaf': 4, 'max_depth': 7}</td>
      <td>0.807781</td>
    </tr>
    <tr>
      <th>0</th>
      <td>LR</td>
      <td>LR</td>
      <td>{}</td>
      <td>0.660226</td>
    </tr>
    <tr>
      <th>4</th>
      <td>LR Optuna</td>
      <td>LR</td>
      <td>{'C': 1.2067245262919604, 'class_weight': None}</td>
      <td>0.660150</td>
    </tr>
    <tr>
      <th>1</th>
      <td>LR с весами</td>
      <td>LR</td>
      <td>{'class_weight': 'balanced'}</td>
      <td>0.599350</td>
    </tr>
  </tbody>
</table>

<a name="s4"></a>


## 4. Порог, стоимость и калибровка

Вероятность 0,08 означает, что при обычном пороге 0,5 проверку не назначат. При пороге 0,04 заявку отправят на проверку. Считаем, сколько будет стоить каждое такое правило, и выбираем самое дешёвое до обращения к тесту.

```python
# Каждую строку оценивает модель, обученная на остальных фолдах.
oof = cross_val_predict(best, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
# На сетке из 101 порога найдём компромисс между пропуском и ложной тревогой.
costs = pd.DataFrame(
    # Сравниваем вероятности с каждым порогом и записываем ошибки в отдельную строку.
    [{"Порог": t, **scores_p(y_train, oof >= t)} for t in np.linspace(0, 1, 101)]
)
# idxmin находит строку с наименьшими затратами. loc берёт из этой строки число в столбце «Порог».
threshold = costs.loc[costs["Стоимость"].idxmin(), "Порог"]
display(costs.loc[costs["Порог"].isin([threshold, 0.5])])
# Теперь один раз обучаем победителя на всех доступных обучающих строках.
best.fit(X_train, y_train)
# Извлекаем вероятность класса 1 для отложенных объектов.
prob = best.predict_proba(X_test)[:, 1]
# Применяем выбранную границу и превращаем True и False в 1 и 0.
pred = (prob >= threshold).astype(int)
display(pd.Series(scores_p(y_test, pred), name="Тест").to_frame())
print("ROC-AUC", roc_auc_score(y_test, prob), "AP", average_precision_score(y_test, prob))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Порог</th>
      <th>Recall p</th>
      <th>Precision p</th>
      <th>F1 p</th>
      <th>FN</th>
      <th>FP</th>
      <th>Стоимость</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>0.04</td>
      <td>0.872093</td>
      <td>0.441176</td>
      <td>0.585938</td>
      <td>11</td>
      <td>95</td>
      <td>205</td>
    </tr>
    <tr>
      <th>50</th>
      <td>0.50</td>
      <td>0.604651</td>
      <td>0.852459</td>
      <td>0.707483</td>
      <td>34</td>
      <td>9</td>
      <td>349</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Тест</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Recall p</th>
      <td>0.827586</td>
    </tr>
    <tr>
      <th>Precision p</th>
      <td>0.333333</td>
    </tr>
    <tr>
      <th>F1 p</th>
      <td>0.475248</td>
    </tr>
    <tr>
      <th>FN</th>
      <td>5.000000</td>
    </tr>
    <tr>
      <th>FP</th>
      <td>48.000000</td>
    </tr>
    <tr>
      <th>Стоимость</th>
      <td>98.000000</td>
    </tr>
  </tbody>
</table>

```text
ROC-AUC 0.9034228273317216 AP 0.7285826267792576
```

### Вывод по опыту
Внутри train порог 0,04 снизил стоимость с 349 до 205. Пропущенных нарушений стало 11 вместо 34, а ложных тревог — 95 вместо 9. На отложенных заявках получили 5 пропусков и 48 ложных тревог. Итоговая стоимость равна 5 × 10 + 48 = 98. Если отдел не успевает обработать такой поток, переходите к ограничению по K.

Если ста заявкам модель дала риск около 20%, примерно в двадцати из них ожидаем нарушение. График помогает проверить это соответствие. Точки ниже диагонали означают, что реальных нарушений меньше, чем ожидала модель.

```python
from sklearn.calibration import CalibrationDisplay

# Диагональ означает совпадение вероятности с фактической долей событий в группе.
CalibrationDisplay.from_predictions(
    # Разбиваем прогнозы на пять групп примерно одинаковой численности.
    y_test, prob, n_bins=5, strategy="quantile", name=winner["Опыт"]
)
plt.show()
print("Brier", brier_score_loss(y_test, prob))
# Разбираем наиболее уверенные пропуски. Присваивание массива идёт по порядку X_test.
errors = X_test.assign(actual=y_test, probability=prob, predicted=pred)
# Отбираем пропущенные нарушения с самыми низкими оценками риска.
display(errors.query("actual == 1 and predicted == 0").nsmallest(4, "probability"))
```

![Результат 1](img/07_Models-1.png)

```text
Brier 0.049386169761419296
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>x0</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
      <th>x4</th>
      <th>x5</th>
      <th>x6</th>
      <th>x7</th>
      <th>actual</th>
      <th>probability</th>
      <th>predicted</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>461</th>
      <td>0.309070</td>
      <td>2.475522</td>
      <td>-0.337010</td>
      <td>-3.099009</td>
      <td>-0.422618</td>
      <td>0.158207</td>
      <td>0.617225</td>
      <td>-2.005576</td>
      <td>1</td>
      <td>0.005318</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1042</th>
      <td>0.434507</td>
      <td>-1.557371</td>
      <td>0.125261</td>
      <td>-0.117965</td>
      <td>0.022143</td>
      <td>0.569494</td>
      <td>0.487570</td>
      <td>-0.268298</td>
      <td>1</td>
      <td>0.010726</td>
      <td>0</td>
    </tr>
    <tr>
      <th>880</th>
      <td>0.509292</td>
      <td>1.316639</td>
      <td>0.582786</td>
      <td>-1.381561</td>
      <td>0.036081</td>
      <td>0.415463</td>
      <td>-0.617886</td>
      <td>0.687067</td>
      <td>1</td>
      <td>0.011514</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1000</th>
      <td>1.770263</td>
      <td>4.459142</td>
      <td>1.263775</td>
      <td>-2.687817</td>
      <td>0.947360</td>
      <td>1.247143</td>
      <td>-3.122998</td>
      <td>0.358207</td>
      <td>1</td>
      <td>0.013357</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

### Интерпретация
Brier — средняя квадратичная ошибка вероятности, меньше лучше. Если при заявленных 0,8 событие встречается лишь в половине случаев, модель переоценивает риск. Для коррекции сравните CalibratedClassifierCV с method="sigmoid" и "isotonic" внутри обучения. Для изотонической калибровки нужно больше наблюдений. После коррекции порог выбирают заново. Поиск параметров уже использовал обучающие фолды, поэтому OOF-стоимость служит для настройки, итог даёт отложенная часть.

<a name="s5"></a>


## 5. Gain, Lift и ограничение на число проверок

Допустим, из 100 заявок 10 содержат нарушение. Проверили первые 20 и нашли 6. Точность списка равна 6/20 = 30%, нашли 6/10 = 60% всех нарушений. Доля нарушений в списке втрое выше общей, поэтому Lift равен 3.

```python
def top_metrics(actual, probability, k):
    """Оценивает первые k мест после сортировки по убыванию риска."""
    # Проверяем размер списка и исключаем деление на ноль при отсутствии событий.
    if not 1 <= k <= len(actual) or np.sum(actual) == 0:
        raise ValueError("Проверьте размер списка и наличие событий")
    # Индексы после сортировки позиционные. Приводим Series к массиву перед выбором.
    idx = np.argsort(-np.asarray(probability), kind="stable")[:k]
    # Складываем бинарные ответы выбранных заявок, получая число найденных нарушений.
    hits = np.asarray(actual)[idx].sum()
    return {
        "K": k,
        # Считаем долю подтверждённых нарушений в выбранном списке.
        "Precision@K": hits / k,
        # Делим число найденных нарушений на их общее количество.
        "Gain": hits / np.sum(actual),
        # Сравниваем точность списка с частотой нарушений во всей выборке.
        "Lift": (hits / k) / np.mean(actual),
    }


display(pd.DataFrame([top_metrics(y_test, prob, k) for k in [10, 30, 60, len(y_test)]]))
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>K</th>
      <th>Precision@K</th>
      <th>Gain</th>
      <th>Lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>10</td>
      <td>0.900000</td>
      <td>0.310345</td>
      <td>9.310345</td>
    </tr>
    <tr>
      <th>1</th>
      <td>30</td>
      <td>0.700000</td>
      <td>0.724138</td>
      <td>7.241379</td>
    </tr>
    <tr>
      <th>2</th>
      <td>60</td>
      <td>0.383333</td>
      <td>0.793103</td>
      <td>3.965517</td>
    </tr>
    <tr>
      <th>3</th>
      <td>300</td>
      <td>0.096667</td>
      <td>1.000000</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>

Gain показывает долю всех нарушений в выбранном списке. Lift равен отношению точности списка к общей частоте нарушений. При выборе всех строк обе величины равны 1. Если проверяющий успевает обработать только 30 заявок, показателен ряд K=30. Для выдачи отдельно по пользователям дополнительно посчитайте метрики на каждый запрос и затем усредните.
