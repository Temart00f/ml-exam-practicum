# Практикум по машинному обучению

[Как читать код с нуля](read/00_Start.md) · [Пример экзамена А → В → С](read/Report_01.md) · [Ошибки Python и sklearn](read/00_Start.md#s11)

Если путаешься в `X_train`, `y_test` и `predict`, открой [первый пример с тремя квартирами](read/00_Start.md). В каждой главе перед кодом есть короткий разбор. Сначала прочитай его, затем посмотри на результат под кодом. Так проще понять, зачем понадобилась каждая строка.

Открывайте разделы прямо на GitHub. Код, результаты выполнения, таблицы и рисунки уже на странице. Для поиска по открытой главе нажмите **Ctrl + F** и введите имя метода или параметра.

## Как читать рядом с Pracs5

**[Начинаем с Warcraft на том же CSV](read/10_Warcraft.md)** · [Ноутбук](10_Warcraft.ipynb)

Сначала разбираем знакомые поля грибов, затем сравниваем подготовку данных и обучение с [отчётом по датчикам](read/Report_01.md). В учебном прогоне используем 5 000 строк для обучения и все 12 195 тестовых строк. Код и результаты доступны прямо на странице.

[Правила для пропусков](read/10_Warcraft.md#missing) · [Пропорции и One-Hot](read/10_Warcraft.md#features) · [Фолды](read/10_Warcraft.md#folds) · [Optuna](read/10_Warcraft.md#search) · [Ошибки](read/10_Warcraft.md#test) · [Что меняем на экзамене](read/10_Warcraft.md#transfer)

| Этап в warcraft.ipynb | Где смотрим тот же шаг |
|---|---|
| [2.3. Скалирование данных](https://github.com/terracodum/Pracs5/blob/main/warcraft.ipynb#toc2_3_) | [Подготовка A, B, y_tr, y_va и вызов score_folds](read/07_Models.md#s2) |
| [4.1. Пробы Optuna](https://github.com/terracodum/Pracs5/blob/main/warcraft.ipynb#toc4_1_) | [START_PARAMS, suggest_parameters и tune_pair](read/07_Models.md#s3) |
| [4.2. Обучение победителя](https://github.com/terracodum/Pracs5/blob/main/warcraft.ipynb#toc4_2_) | [Выбор из cv_results и сборка final_pipeline в отчёте](read/Report_01.md#s7) |
| [5.1. Проверка на тесте](https://github.com/terracodum/Pracs5/blob/main/warcraft.ipynb#toc5_1_) | [Метрики и матрица ошибок для четырёх действий](read/Report_01.md#s8) |

В главе 07 проверяем 3 модели на 2 наборах признаков, по 8 попыток и 5 фолдов. В отчёте делим по людям и проверяем все 11 сочетаний параметров на 4 групповых фолдах. В [быстром старте](read/00_Start.md#s3) тот же цикл можно разобрать на маленькой таблице без Optuna.

## Как узнать свой вариант по условию

| Если в задании сказано… | Что попробовать и где посмотреть код |
|---|---|
| «Сравните методы заполнения» | [Среднее, медиана, KNN и IterativeImputer на одинаковых пропусках](read/06_Preprocessing.md#s2) |
| «Найдите аномальные объекты» | [IQR, Z-score и IsolationForest](read/06_Preprocessing.md#s3) |
| «Много категорий, в тесте новые значения» | [One-Hot, Ordinal и Target](read/06_Preprocessing.md#s4) · [Частоты и CatBoost](read/06_Preprocessing.md#s5) |
| «Пропустить опасный объект дороже» | [Наивный прогноз и веса](read/07_Models.md#s1) · [Порог и стоимость](read/07_Models.md#s4) |
| «Подберите параметры нескольких моделей» | [Перебор с группами](read/Report_01.md#s7) · [Optuna и XGBoost](read/07_Models.md#s3) |
| «Можно проверить только 30 заявок» | [Precision@K, Gain и Lift](read/07_Models.md#s5) |
| «Нужно предсказать следующий день» | [Лаги, скользящее среднее, сезонная база, Ridge и лес](read/08_Scenarios.md#s1) |
| «Несколько событий на клиента» | [JSON, агрегаты и сдвиг по клиентам](read/08_Scenarios.md#s2) · [Групповое разделение](read/01_Data.md#s3) |
| «На входе обращения или картинки» | [TF-IDF, LinearSVC и Байес](read/08_Scenarios.md#s3) · [Пиксели, PCA и SVM](read/08_Scenarios.md#s5) |
| «Разбейте объекты на группы без меток» | [KMeans, иерархия, DBSCAN и силуэт](read/08_Scenarios.md#s4) |
| «Оцените порядок рекомендаций» | [MRR, Precision@K и NDCG](read/08_Scenarios.md#s6) |
| «Много нулей в сумме покупки» | [Прямая регрессия и два этапа](read/09_Regression_Cases.md#s1) |
| «Нужен запас на 90% случаев» | [Линейные квантили и бустинг](read/09_Regression_Cases.md#s2) |
| «Часть событий пока не произошла» | [Каплан–Майер, Кокс и C-index](read/09_Regression_Cases.md#s3) |

### Где искать знакомые функции из Pracs5

В начале каждого раздела приведены условия примера. Прочитайте определение функции, затем её вызов и вывод. При переносе замените имена полей и проверьте, что означает одна строка.

- [06_Preprocessing.ipynb](06_Preprocessing.ipynb) — `fit_imputer`, `fit_bounds`, `flag_outliers`, `make_encoder`, `make_variant_preprocessing`, `encoder_cv`.
- [07_Models.ipynb](07_Models.ipynb) — `scores_p`, `make_classifier`, `score_folds`, `summarize_folds`, `suggest_parameters`, `tune_pair`.
- [08_Scenarios.ipynb](08_Scenarios.ipynb) — `add_time_features`, `calculate_metrics_reg` и независимые примеры для разных входных данных.
- [09_Regression_Cases.ipynb](09_Regression_Cases.ipynb) — `train_model`, `calculate_metrics_reg` и сравнение регрессионных подходов.

Примеры адаптированы к задачам этой подборки. В учебной задаче о заявках положительная метка равна 1. В отчёте об активности четыре класса, поэтому вместо метрик одного опасного класса используется macro F1. Ориентиры по стилю — [warcraft.ipynb](https://github.com/terracodum/Pracs5/blob/9561d122377bd9016f3e4a91b06ff53500e1ceb7/warcraft.ipynb) и [лекционные примеры](https://github.com/terracodum/Pracs5/tree/9561d122377bd9016f3e4a91b06ff53500e1ceb7/lecture).

## Выберите задачу

| Что нужно сделать | Читать на сайте | Jupyter |
|---|---|---|
| Получить готовый шаблон | [Классификация](read/00_Start.md#s1) · [Регрессия](read/00_Start.md#s6) · [Сохранение](read/00_Start.md#s5) | [00_Start](00_Start.ipynb) |
| Подготовить данные | [CSV и merge](read/01_Data.md#s1) · [Пропуски и дубли](read/01_Data.md#s2) · [Разбиение и выбросы](read/01_Data.md#s3) · [Pipeline](read/01_Data.md#s4) | [01_Data](01_Data.ipynb) |
| Найти связи | [Два числа](read/02_EDA.md#s1) · [Число и класс](read/02_EDA.md#s2) · [Две категории](read/02_EDA.md#s3) · [Отбор признаков](read/02_EDA.md#s4) | [02_EDA](02_EDA.ipynb) |
| Предсказать категорию | [Семь моделей](read/03_Classification.md) · [F1, ROC, PR](read/03_Classification.md#s9) · [Порог](read/03_Classification.md#s10) | [03_Classification](03_Classification.ipynb) |
| Предсказать число | [Одиннадцать моделей](read/04_Regression.md) · [MAE, RMSE, R²](read/04_Regression.md#s13) · [Логарифм цели](read/04_Regression.md#s14) | [04_Regression](04_Regression.ipynb) |
| Сделать приложение | [Экраны](read/05_App.md) · [Чтение файла](read/05_App.md#s3) · [Форма](read/05_App.md#s4) · [Тест](read/05_App.md#s6) | [05_App](05_App.ipynb) |
| Посмотреть решение прошлого года | [А. Подготовка](read/Report_01.md#s1) · [В. Анализ](read/Report_01.md#s5) · [Подбор](read/Report_01.md#s7) · [Оценка](read/Report_01.md#s8) · [С. Сервис](read/Report_01.md#s10) | [Report_01](Report_01.ipynb) |

## Поиск по алгоритму

| Семейство | Классификация | Регрессия |
|---|---|---|
| Линейные | [LogisticRegression](read/03_Classification.md#s2) | [OLS](read/04_Regression.md#s2) · [Ridge](read/04_Regression.md#s3) · [Lasso](read/04_Regression.md#s4) · [ElasticNet](read/04_Regression.md#s5) |
| Соседи | [KNN](read/03_Classification.md#s3) | [KNN](read/04_Regression.md#s8) |
| Деревья | [Дерево](read/03_Classification.md#s4) · [Лес](read/03_Classification.md#s5) | [Дерево](read/04_Regression.md#s10) · [Лес](read/04_Regression.md#s11) |
| Опорные векторы | [SVC](read/03_Classification.md#s6) | [SVR](read/04_Regression.md#s9) |
| Бустинг | [HistGradientBoosting](read/03_Classification.md#s8) | [GradientBoosting](read/04_Regression.md#s12) |
| Другие методы | [GaussianNB](read/03_Classification.md#s7) | [Huber](read/04_Regression.md#s6) · [Полиномы](read/04_Regression.md#s7) |

## Профиль активности

В примере 3 499 наблюдений после очистки. Участники разделены на 25 обучающих и 7 тестовых. Случайный лес выбран по групповой кросс-валидации. На тесте его macro F1 равен 0,8996. Подробные выводы, матрица ошибок и ROC-кривые находятся в [разделе оценки](read/Report_01.md#s8).

[Исходник приложения](C/app.py) · [Четыре слайда](C/demo.pptx) · [Зависимости](requirements.txt)

Для чтения установка не нужна. Для повторного выполнения разделов с экзаменационными данными потребуются локальные файлы задания и результаты модулей. Полные исходные таблицы, условия, бинарные модели и архивы сдачи хранятся локально. Примеры 00, 02–04 и 06–09 используют встроенные или сгенерированные данные.
