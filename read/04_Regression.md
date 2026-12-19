[← Все темы](../README.md) · [Ноутбук](../04_Regression.ipynb)

# Регрессия · прогноз числа и разбор ошибок
**Когда применять** — цена, длительность, расход, объём. Сначала уточните единицу цели и момент прогноза. Удалите поля, которые появятся позже. Встроенный набор diabetes из sklearn подходит для учебного сравнения числовых моделей. Здесь прогнозируем числовой индекс. pandas оформляет результаты, matplotlib показывает ошибки.

[Сравнение](#cv) · [Диагностика](#diag) · [Логарифм](#log)

[Одинаковые фолды и метрика](#s1) · [OLS · линейная регрессия](#s2) · [Ridge · L2](#s3) · [Lasso · L1](#s4) · [ElasticNet · смешанный штраф](#s5) · [Huber · устойчивое обучение](#s6) · [Polynomial · взаимодействия](#s7) · [KNN · локальное среднее](#s8) · [SVR · коридор ошибки](#s9) · [Tree · сегменты](#s10) · [Forest · усреднение](#s11) · [Boosting · исправление ошибок](#s12) · [Оценка и диагностика](#s13) · [Скошенная положительная цель](#s14)

<a name="cv"></a>

<a name="s1"></a>

## Одинаковые фолды и метрика
Выбираем MAE, если промах на 10 единиц примерно вдвое дороже промаха на 5. Тогда разумная константа — медиана. Для квадратичной ошибки базовой константой служит среднее. sklearn максимизирует scoring, поэтому neg_mean_absolute_error нужно сменить знак ровно один раз. Для повторов клиентов замените KFold на GroupKFold и передайте groups в fit.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split,KFold,GridSearchCV
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet,HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
data,target = load_diabetes(return_X_y=True,as_frame=True,scaled=False)
X,Xt,y,yt = train_test_split(data,target,test_size=.2,random_state=42)
cv = KFold(5,shuffle=True,random_state=42)
runs = {}
def compare(name,model,params,scale=False):
    pipe = Pipeline([('scale',StandardScaler() if scale else 'passthrough'),('reg',model)])
    grid = GridSearchCV(pipe,{'reg__'+k:v for k,v in params.items()},
                        cv=cv,scoring='neg_mean_absolute_error',error_score='raise')
    grid.fit(X,y)
    runs[name] = grid
    print(name,round(-grid.best_score_,2),grid.best_params_)
display(y.describe())
compare('База',DummyRegressor(strategy='median'),{})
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

```text
База 66.47 {}
```

<a name="s2"></a>

## OLS · линейная регрессия
Минимизирует сумму квадратов остатков. Начните с неё при приблизительно аддитивных эффектах. Коэффициент показывает изменение прогноза при увеличении признака на единицу и фиксированных остальных. Сильно связанные признаки делают отдельные веса нестабильными. Квадрат ошибки усиливает влияние крайних наблюдений.

```python
compare("OLS", LinearRegression(),
        {}, scale=False)
```

```text
OLS 45.05 {}
```

<a name="s3"></a>

## Ridge · L2
К сумме квадратов добавляется штраф alpha за сумму квадратов весов. Это стабилизирует решение при коррелирующих полях. Чем больше alpha, тем сильнее сжатие. Масштабируем до обучения, иначе штраф по-разному действует на рубли и тысячи рублей.

```python
compare("Ridge", Ridge(),
        {'alpha':[.01,1,10,100,1000]}, scale=True)
```

```text
Ridge 45.0 {'reg__alpha': 1}
```

<a name="s4"></a>

## Lasso · L1
Штраф на абсолютные значения способен обнулить коэффициенты. Подходит для разреженного решения. Из похожих полей алгоритм может нестабильно выбирать одно. Проверяйте число ненулевых весов и сходимость. Слишком большая alpha оставит почти одну константу.

```python
compare("Lasso", Lasso(max_iter=20000),
        {'alpha':[.01,.1,1,5,20]}, scale=True)
```

```text
Lasso 44.96 {'reg__alpha': 0.1}
```

<a name="s5"></a>

## ElasticNet · смешанный штраф
Для нескольких групп связанных переменных объединяем L1 и L2. l1_ratio у 1 приближает Lasso, у 0 усиливает долю L2. Совместно выбираем величину и состав штрафа. Значения alpha разных семейств напрямую несопоставимы.

```python
compare("ElasticNet", ElasticNet(max_iter=20000),
        {'alpha':[.1,1,5],'l1_ratio':[.2,.8]}, scale=True)
```

```text
ElasticNet 45.02 {'reg__alpha': 0.1, 'reg__l1_ratio': 0.8}
```

<a name="s6"></a>

## Huber · устойчивое обучение
Вблизи нуля ошибка квадратичная, на больших остатках линейная. Уместно при редких экстремальных ответах. Чем меньше epsilon, тем раньше ослабляется вклад большого остатка. Ошибочные единицы и аномальные входные признаки всё равно проверяйте отдельно.

```python
compare("Huber", HuberRegressor(max_iter=1000),
        {'epsilon':[1.2,1.5,2]}, scale=True)
```

```text
Huber 45.05 {'reg__epsilon': 2}
```

<a name="s7"></a>

## Polynomial · взаимодействия
Добавляем квадраты и попарные произведения, затем нормируем новые столбцы и используем Ridge. Подходит для плавного изгиба при малом числе входов. include_bias=False убирает дублирующую константу. Высокие степени быстро увеличивают число полей и риск плохой экстраполяции.

```python
compare("Polynomial", make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge()),
        {'ridge__alpha':[10,100,1000]}, scale=True)
```

```text
Polynomial 46.36 {'reg__ridge__alpha': 100}
```

<a name="s8"></a>

## KNN · локальное среднее
Прогноз равен среднему соседних ответов. Малое k делает поверхность неровной, большое приближает её к общему среднему. Взвешивание по расстоянию подчёркивает ближайшие примеры. Вне диапазона известных ответов такой прогноз не выйдет.

```python
compare("KNN", KNeighborsRegressor(),
        {'n_neighbors':[5,15,35],'weights':['uniform','distance']}, scale=True)
```

```text
KNN 47.59 {'reg__n_neighbors': 15, 'reg__weights': 'distance'}
```

<a name="s9"></a>

## SVR · коридор ошибки
Ошибки в пределах epsilon не штрафуются. Задайте его в единицах цели. C регулирует стоимость выхода из коридора, gamma — локальность RBF. Работает на умеренных объёмах. При изменении масштаба y подбирайте параметры повторно.

```python
compare("SVR", SVR(),
        {'C':[10,100,500],'epsilon':[5,15],'gamma':['scale',.01]}, scale=True)
```

```text
SVR 44.94 {'reg__C': 100, 'reg__epsilon': 15, 'reg__gamma': 0.01}
```

<a name="s10"></a>

## Tree · сегменты
При squared_error дерево делит строки так, чтобы уменьшить сумму квадратов внутри листьев, и возвращает среднее в листе. При absolute_error прогнозирует медиану. Полезно для пороговых правил. Увеличение min_samples_leaf сглаживает прогноз.

```python
compare("Tree", DecisionTreeRegressor(random_state=42),
        {'max_depth':[3,6],'min_samples_leaf':[5,20]}, scale=False)
```

```text
Tree 51.42 {'reg__max_depth': 6, 'reg__min_samples_leaf': 20}
```

<a name="s11"></a>

## Forest · усреднение
Лес усредняет деревья и уменьшает разброс единичного дерева. Подходит при взаимодействиях без явной формулы. Ограничивайте размер листьев, меняйте долю признаков. В задачах с растущим временным трендом лес слабо экстраполирует за известный диапазон.

```python
compare("Forest", RandomForestRegressor(n_estimators=70,random_state=42),
        {'min_samples_leaf':[2,10],'max_features':[.6,1.0]}, scale=False)
```

```text
Forest 47.76 {'reg__max_features': 1.0, 'reg__min_samples_leaf': 10}
```

<a name="s12"></a>

## Boosting · исправление ошибок
При квадратичной потере следующее дерево приближает остатки предыдущей суммы. Небольшие деревья и малый шаг снижают риск переобучения. Подбирайте learning_rate вместе с n_estimators. Для асимметричной стоимости ошибки рассмотрите loss='quantile' и нужный квантиль alpha.

```python
compare("Boosting", GradientBoostingRegressor(max_depth=2,random_state=42),
        {'learning_rate':[.03,.1],'n_estimators':[50,120]}, scale=False)
```

```text
Boosting 47.65 {'reg__learning_rate': 0.1, 'reg__n_estimators': 120}
```

<a name="diag"></a>

<a name="s13"></a>

## Оценка и диагностика
MAE — средний модуль ошибки, RMSE возвращает корень из среднего квадрата в единицы цели и сильнее реагирует на крупные ошибки. R² = 1 − SSE/SST сравнивает с константой, равной среднему проверяемого y. Может быть отрицательным. Это не процент правильных прогнозов. MAPE делит на фактическое значение и становится ненадёжной около нуля. sklearn возвращает долю, для процентов умножьте на 100.

```python
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
scores = pd.Series({k:-r.best_score_ for k,r in runs.items()}).sort_values()
display(scores)
best = runs[scores.index[0]].best_estimator_
pred = best.predict(Xt)
err = yt-pred
print('Выбор',scores.index[0])
print('MAE',mean_absolute_error(yt,pred),'RMSE',np.sqrt(mean_squared_error(yt,pred)),
      'R²',r2_score(yt,pred))
print('У 90% строк модуль ошибки не выше',err.abs().quantile(.9))
fig,ax = plt.subplots(1,2,figsize=(10,4),layout='constrained')
ax[0].scatter(yt,pred,alpha=.6)
ax[0].plot([yt.min(),yt.max()],[yt.min(),yt.max()],'k--')
ax[0].set(xlabel='Факт',ylabel='Прогноз')
ax[1].scatter(pred,err,alpha=.6)
ax[1].axhline(0,color='black')
ax[1].set(xlabel='Прогноз',ylabel='Факт минус прогноз')
plt.show()
display(pd.DataFrame({'факт':yt,'прогноз':pred,'остаток':err}).loc[err.abs().nlargest(5).index])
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

### Как читать графики
Под диагональю модель занижает ответ. Положительный остаток означает такое же занижение. Дуга на правом графике подсказывает проверить нелинейность, расширяющаяся воронка — неодинаковый разброс. Проверьте, где сконцентрированы крупные ошибки, и сравните с ценой ошибки в задаче. Не удаляйте неудобные строки из теста.
<a name="log"></a>

<a name="s14"></a>

## Скошенная положительная цель
Для цен с длинным правым хвостом log1p сжимает большие значения. Обратная expm1 возвращает единицы. TransformedTargetRegressor делает это внутри обучения, поэтому MAE при CV измеряется на исходной шкале. При y ≤ −1 log1p не определён. Обратное преобразование среднего логарифма может сместить прогноз среднего вниз. Этот опыт сравниваем только на train.

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_score
linear = make_pipeline(StandardScaler(),Ridge(alpha=10))
logged = TransformedTargetRegressor(regressor=linear,func=np.log1p,inverse_func=np.expm1)
for model in [linear,logged]:
    print(type(model).__name__,-cross_val_score(model,X,y,cv=cv,scoring='neg_mean_absolute_error').mean())
```

```text
Pipeline 45.0604351940748
```

```text
TransformedTargetRegressor
```

```text
45.932141614562376
```
