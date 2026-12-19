# Практикум по машинному обучению

[Быстрый старт](read/00_Start.md) · [Пример экзамена А → В → С](read/Report_01.md) · [Ошибки Python и sklearn](read/00_Start.md#s11)

Открывайте разделы прямо на GitHub. Код, результаты выполнения, таблицы и рисунки уже на странице. Для поиска по открытой главе нажмите **Ctrl + F** и введите имя метода или параметра.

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

Для чтения установка не нужна. Для повторного выполнения разделов с экзаменационными данными потребуются локальные файлы задания и результаты модулей. Полные исходные таблицы, условия, бинарные модели и архивы сдачи хранятся локально. Примеры 00, 02, 03 и 04 используют встроенные или сгенерированные данные.