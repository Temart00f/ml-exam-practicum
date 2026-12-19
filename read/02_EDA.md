[← Все темы](../README.md) · [Ноутбук](../02_EDA.ipynb)

# Исследование данных и поиск зависимостей

**Содержание**

- [1. Два числа](#s1)
- [2. Число и класс](#s2)
- [3. Две категории](#s3)
- [4. Отбор и интерпретация](#s4)


**Быстрый выбор.** Два числа → диаграмма рассеяния и корреляции. Число и класс → распределения, ANOVA, Краскел–Уоллис, MI. Две категории → таблица сопряжённости, χ² и V Крамера. Числовая цель → F-регрессия, MI и ошибки модели. pandas строит таблицы, matplotlib рисует, scipy.stats проверяет гипотезы, sklearn ранжирует признаки.

[Числа](#num) · [Классы](#cat) · [Категории](#two) · [Отбор](#select)

```python
# Выделяем контроль до анализа связей. Оценивать признаки по ответам теста нельзя.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Получаем признаки как DataFrame и цель как Series с общим индексом.
X_train, y_train = load_iris(return_X_y=True, as_frame=True)
X_train.columns = [
    "длина чашелистика",
    "ширина чашелистика",
    "длина лепестка",
    "ширина лепестка",
]
# Получаем признаки и ответы обеих частей одним согласованным разбиением.
X_train, X_test, y_train, y_test = train_test_split(
    # Сохраняем соотношение сортов цветов при случайном разбиении.
    X_train, y_train, stratify=y_train, random_state=42
)
display(X_train.describe().T, y_train.value_counts())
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
  </thead>
  <tbody>
    <tr>
      <th>длина чашелистика</th>
      <td>112.0</td>
      <td>5.877679</td>
      <td>0.853262</td>
      <td>4.3</td>
      <td>5.100</td>
      <td>5.8</td>
      <td>6.400</td>
      <td>7.9</td>
    </tr>
    <tr>
      <th>ширина чашелистика</th>
      <td>112.0</td>
      <td>3.066071</td>
      <td>0.443685</td>
      <td>2.0</td>
      <td>2.800</td>
      <td>3.0</td>
      <td>3.325</td>
      <td>4.4</td>
    </tr>
    <tr>
      <th>длина лепестка</th>
      <td>112.0</td>
      <td>3.764286</td>
      <td>1.783753</td>
      <td>1.1</td>
      <td>1.575</td>
      <td>4.3</td>
      <td>5.100</td>
      <td>6.9</td>
    </tr>
    <tr>
      <th>ширина лепестка</th>
      <td>112.0</td>
      <td>1.193750</td>
      <td>0.770314</td>
      <td>0.1</td>
      <td>0.300</td>
      <td>1.3</td>
      <td>1.825</td>
      <td>2.5</td>
    </tr>
  </tbody>
</table>

```text
target
0    38
2    37
1    37
Name: count, dtype: int64
```

<a name="num"></a>

<a name="s1"></a>


## 1. Два числа
Гистограмма показывает асимметрию и несколько пиков. Диаграмма рассеяния обнаруживает изгиб, кластеры и точки с большим влиянием. Пирсон делит ковариацию на произведение стандартных отклонений. Спирмен делает это после ранжирования. Кендалл сравнивает согласованные и несогласованные пары. Для константы корреляция не определена. При пропусках pandas берёт доступные пары, поэтому размеры выборок могут различаться.

```python
# Смотрим сразу на распределение, отдельные точки и корреляции. Буквы на карте идут в порядке столбцов.
fig, ax = plt.subplots(1, 3, figsize=(13, 3), layout="constrained")
# Делим диапазон третьего признака на 14 интервалов и считаем частоты.
X_train.iloc[:, 2].hist(ax=ax[0], bins=14)
ax[0].set_title("Длина лепестка, см")
# Координаты задают два измерения цветка, цвет точки соответствует классу.
ax[1].scatter(X_train.iloc[:, 2], X_train.iloc[:, 3], c=y_train, cmap="viridis")
ax[1].set(xlabel="Длина, см", ylabel="Ширина, см")
# Фиксируем шкалу корреляции для сопоставления положительных и отрицательных связей.
im = ax[2].imshow(X_train.corr(), vmin=-1, vmax=1, cmap="coolwarm")
ax[2].set(
    # Привязываем короткие буквенные подписи к позициям четырёх признаков.
    xticks=range(4), yticks=range(4), xticklabels=list("ABCD"), yticklabels=list("ABCD")
)
# Добавляем легенду, переводящую цвет ячейки в коэффициент.
fig.colorbar(im, ax=ax[2])
plt.show()
print(dict(zip("ABCD", X_train.columns)))
# Меняем способ вычисления связи, сохраняя одну и ту же пару столбцов.
for method in ["pearson", "spearman", "kendall"]:
    print(method, X_train.corr(method).iloc[2, 3].round(3))
```

![Результат 1](img/02_EDA-1.png)

```text
{'A': 'длина чашелистика', 'B': 'ширина чашелистика', 'C': 'длина лепестка', 'D': 'ширина лепестка'}
pearson 0.964
spearman 0.94
kendall 0.811
```

### Когда ноль вводит в заблуждение
У симметричной параболы рост на одной стороне компенсирует падение на другой. Взаимная информация измеряет, насколько знание X уменьшает неопределённость Y. Она улавливает немонотонность, не показывает знак и зависит от оценки плотности. Сравниваем с перемешанной целью. Для непрерывного y нужен mutual_info_regression, для категорий — mutual_info_classif.

```python
# Сравним известную квадратичную зависимость с её разрушенной копией. Перестановка сохраняет распределение цели.
from sklearn.feature_selection import mutual_info_regression, f_regression

# Создаём равномерную сетку, симметричную относительно нуля.
u = np.linspace(-2, 2, 301)
# Получаем точную нелинейную зависимость с одинаковыми ответами для противоположных входов.
v = u**2
print("Пирсон", stats.pearsonr(u, v).statistic)
print("Линейный F", f_regression(u[:, None], v)[0])
# Вторая попытка случайно переставляет ответы, разрушая связь с исходными входами.
for target in [v, np.random.default_rng(42).permutation(v)]:
    print("MI", mutual_info_regression(u[:, None], target, random_state=42))
```

```text
Пирсон 2.83500449399175e-16
Линейный F [1.93799317e-29]
MI [2.76326228]
MI [0.00779049]
```

<a name="cat"></a>

<a name="s2"></a>


## 2. Число и класс
Сначала сравните медианы и перекрытие ящиков. ANOVA проверяет равенство средних независимых групп при близких дисперсиях и нормальных остатках. Для двух независимых групп с разными дисперсиями подойдёт t-тест Уэлча. При сильной асимметрии Краскел–Уоллис сравнивает ранги. Различие медиан можно утверждать при сходной форме распределений. Для пар до/после нужны парные тесты.

Малое p означает, что при нулевой гипотезе столь же или более экстремальная статистика маловероятна. Оно не измеряет размер эффекта. η² показывает долю разброса между группами.

```python
# Одинаковая метка задаёт группу. Межгрупповую сумму квадратов делим на общий разброс для оценки размера эффекта.
from sklearn.feature_selection import f_classif, mutual_info_classif

# По позиции 2 выбираем третий столбец, сохраняя его индекс.
x = X_train.iloc[:, 2]
# Отбираем длины лепестков по маске каждого класса. Порядок задаётся sorted.
groups = [x[y_train == label] for label in sorted(y_train.unique())]
# Для каждой группы показываем медиану, квартили и крайние наблюдения.
plt.boxplot(groups)
# Позиции ящиков начинаются с единицы, а реальные коды классов могут начинаться с нуля.
plt.xticks([1, 2, 3], sorted(y_train.unique()))
plt.ylabel("Длина лепестка, см")
plt.show()
# Сопоставляем проверку равенства средних и ранговый тест независимых групп.
print(stats.f_oneway(*groups), stats.kruskal(*groups))
# equal_var=False разрешает группам иметь разные дисперсии.
print("Уэлч для 1 и 2:", stats.ttest_ind(groups[1], groups[2], equal_var=False))
# Взвешиваем квадрат отклонения каждой групповой средней числом объектов в группе.
between = sum(len(g) * (g.mean() - x.mean()) ** 2 for g in groups)
# Делим разброс между группами на полный разброс признака.
print("η²", between / ((x - x.mean()) ** 2).sum())
# Получаем по F-статистике и p-значению для каждого входного признака.
f, p = f_classif(X_train, y_train)
display(
    pd.DataFrame(
        # Добавляем оценку взаимной информации, чувствительную и к нелинейным связям.
        {"F": f, "p": p, "MI": mutual_info_classif(X_train, y_train, random_state=42)},
        # Имена признаков становятся подписями строк итоговой таблицы.
        index=X_train.columns,
    # Выводим сверху поля с наибольшим отношением межгруппового разброса к внутригрупповому.
    ).sort_values("F", ascending=False)
)
```

![Результат 2](img/02_EDA-2.png)

```text
F_onewayResult(statistic=902.6911586292468, pvalue=1.4763230388815612e-68) KruskalResult(statistic=97.99099952020285, pvalue=5.266533076215557e-22)
Уэлч для 1 и 2: TtestResult(statistic=-11.173006976891235, pvalue=4.032494206724666e-17, df=68.90053818757613)
η² 0.9430625747963998
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>F</th>
      <th>p</th>
      <th>MI</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>длина лепестка</th>
      <td>902.691159</td>
      <td>1.476323e-68</td>
      <td>1.003704</td>
    </tr>
    <tr>
      <th>ширина лепестка</th>
      <td>783.652351</td>
      <td>2.053561e-65</td>
      <td>1.003285</td>
    </tr>
    <tr>
      <th>длина чашелистика</th>
      <td>104.313453</td>
      <td>4.844536e-26</td>
      <td>0.582893</td>
    </tr>
    <tr>
      <th>ширина чашелистика</th>
      <td>43.075564</td>
      <td>1.638781e-14</td>
      <td>0.285718</td>
    </tr>
  </tbody>
</table>

<a name="two"></a>

<a name="s3"></a>


## 3. Две категории
Разобьём длину на интервалы только для демонстрации. В реальной задаче используйте исходные категории. χ² сопоставляет наблюдаемые количества с ожидаемыми при независимости. Передавайте частоты до нормировки. Для редких ячеек в 2×2 подходит точный тест Фишера. V Крамера нормирует χ² с учётом размера таблицы, значения от 0 до 1. Силу связи интерпретируйте в контексте.

```python
# Для критерия нужны количества. Доли вычисляем только после проверки, перед построением диаграммы.
bins = pd.qcut(x, 3, labels=["короткий", "средний", "длинный"])
# Считаем число наблюдений для каждого сочетания интервала и класса.
counts = pd.crosstab(bins, y_train)
display(counts)
# Получаем статистику χ², p-значение, число степеней свободы и ожидаемые частоты.
chi, p, dof, expected = stats.chi2_contingency(counts, correction=False)
# Нормируем χ² на объём выборки и меньшую размерность таблицы для получения V Крамера.
v = np.sqrt(chi / (counts.to_numpy().sum() * (min(counts.shape) - 1)))
print("Минимум ожидаемых", expected.min(), "p", p, "V", v)
# Делим каждую строку на её сумму, чтобы сравнить доли классов в разных интервалах.
counts.div(counts.sum(axis=1), axis=0).plot.bar(stacked=True, rot=0, ylabel="Доля")
plt.show()
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>target</th>
      <th>0</th>
      <th>1</th>
      <th>2</th>
    </tr>
    <tr>
      <th>длина лепестка</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>короткий</th>
      <td>38</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>средний</th>
      <td>0</td>
      <td>36</td>
      <td>3</td>
    </tr>
    <tr>
      <th>длинный</th>
      <td>0</td>
      <td>1</td>
      <td>34</td>
    </tr>
  </tbody>
</table>

```text
Минимум ожидаемых 11.5625 p 1.9221631536910106e-42 V 0.9481039494175197
```

![Результат 3](img/02_EDA-3.png)

<a name="select"></a>

<a name="s4"></a>


## 4. Отбор и интерпретация
ANOVA и MI выделяют признаки лепестка. Они также сильно связаны между собой. Проверим, достаточно ли двух признаков. SelectKBest внутри Pipeline пересчитывает рейтинг на каждом фолде. Для регрессии замените критерий на f_regression. При проверке множества гипотез контролируйте ложные открытия, например SelectFdr.

Permutation importance измеряет падение качества после перемешивания столбца. Дублирующие признаки могут скрывать важность друг друга. Для оценки используем контрольные строки один раз после выбора. Если будете менять модель по результатам, выделите отдельную валидацию.

```python
# Подбор числа полей идёт внутри CV. Перестановки выполняем после выбора, чтобы измерить потерю качества.
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance

# В каждом фолде отбираем признаки по F, масштабируем и обучаем классификатор.
pipe = make_pipeline(SelectKBest(f_classif), StandardScaler(), LogisticRegression())
# Подбираем число лучших признаков. Вариант all служит контролем без отбора.
search = GridSearchCV(pipe, {"selectkbest__k": [1, 2, 3, "all"]}, cv=4, scoring="f1_macro")
# Обучение видит только train. Преобразования оцениваются заново внутри каждого фолда.
search.fit(X_train, y_train)
print(search.best_params_, search.best_estimator_[0].get_feature_names_out())
# Перемешиваем одно поле за раз. Остальные входы и веса модели фиксированы.
imp = permutation_importance(
    # Повторяем перестановку каждого поля несколько раз, измеряя изменение macro F1.
    search.best_estimator_, X_test, y_test, scoring="f1_macro", n_repeats=15, random_state=42
)
display(
    pd.DataFrame(
        # Отдельно показываем среднее падение качества и его разброс между повторами.
        {"падение F1": imp.importances_mean, "разброс": imp.importances_std},
        # Имена признаков становятся подписями строк итоговой таблицы.
        index=X_train.columns,
    # Вверху будут признаки, перемешивание которых сильнее всего снижает F1.
    ).sort_values("падение F1", ascending=False)
)
```

```text
{'selectkbest__k': 3} ['длина чашелистика' 'длина лепестка' 'ширина лепестка']
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>падение F1</th>
      <th>разброс</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>длина лепестка</th>
      <td>0.357938</td>
      <td>0.068597</td>
    </tr>
    <tr>
      <th>ширина лепестка</th>
      <td>0.260540</td>
      <td>0.055838</td>
    </tr>
    <tr>
      <th>ширина чашелистика</th>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>длина чашелистика</th>
      <td>-0.003251</td>
      <td>0.013026</td>
    </tr>
  </tbody>
</table>
