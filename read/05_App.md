[← Все темы](../README.md) · [Ноутбук](../05_App.ipynb)

# Приложение с прогнозом · как собрать модуль С

**Содержание**

- [1. Как выглядит готовое приложение](#s1)
- [2. Загрузка модели](#s2)
- [3. Проверка таблицы и прогноз](#s3)
- [4. Разметка страницы](#s4)
- [5. Обработчик запроса](#s5)
- [6. Проверка без запуска сервера](#s6)
- [7. Что показать в презентации](#s7)


**Задача** — получить CSV через форму, проверить структуру, запустить сохранённый Pipeline и вернуть две колонки. Ниже весь код из C/app.py по частям. Для просмотра достаточно страницы GitHub. Библиотеки — Flask для интерфейса, pandas для CSV, joblib для модели, стандартные io и base64 для передачи файла в памяти.

<a name="s1"></a>


## 1. Как выглядит готовое приложение
![О проекте](../C/1.png)

Пользователь сначала видит состав датчиков, ограничения и способ получения класса. Если выбрана другая модель, замените текст и параметры. Для регрессии укажите единицу результата и ожидаемую ошибку.

![Форма](../C/2.png)

<a name="s2"></a>


## 2. Загрузка модели
Путь относительно __file__ позволяет запустить скрипт из другого каталога. В Jupyter переменной __file__ обычно нет, там используйте Path('C/model.joblib'). Один раз загружаем доверенный Pipeline при старте. Отдельно в обработчике запроса fit не вызываем. Модель должна обучаться на DataFrame со строковыми названиями, иначе feature_names_in_ может отсутствовать.

```python
from pathlib import Path
from io import BytesIO
import base64

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request

# Используем имя модуля, чтобы Flask определил расположение приложения.
app = Flask(__name__)
# Ограничиваем размер всего входящего запроса пятью мегабайтами.
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024
# Открываем один раз при старте. В файле сохранены и медианы, и обученный лес.
model = joblib.load(Path(__file__).with_name('model.joblib'))
# Берём названия и порядок входов из обученной цепочки.
fields = list(model.feature_names_in_)
```

<a name="s3"></a>


## 3. Проверка таблицы и прогноз
Список нужных полей берём из модели. Проверяем отсутствующие имена до выбора столбцов, затем переводим измерения в числа. Если другая задача использует категории, преобразовывайте только числовые поля. Передавайте таблицу целиком в обученный ColumnTransformer. Один ID может законно повторяться в разных наблюдениях.

```python
def predict_csv(content):
    # Поддерживаем исходную выгрузку с $ и подготовленный CSV с запятыми.
    sep = '$' if b'$' in content.split(b'\n', 1)[0] else ','
    # Строковый тип сохраняет ведущие нули в идентификаторах.
    data = pd.read_csv(BytesIO(content), sep=sep, dtype={'subj_id': 'string'})
    # Собираем все недостающие столбцы для одного сообщения об ошибке.
    missing = [c for c in ['subj_id', *fields] if c not in data]
    if missing:
        raise ValueError('Нет полей: ' + ', '.join(missing))
    # Удаляем пробелы по краям ID до проверки на пустоту.
    ids = data.subj_id.str.strip()
    # Отклоняем пустой файл, пропуски и идентификаторы из одних пробелов.
    if data.empty or ids.fillna('').eq('').any():
        raise ValueError('Нужны записи с заполненным subj_id.')
    # Восстанавливаем порядок осей из обучения. Случайные дополнительные поля исключаем.
    x = data[fields].apply(pd.to_numeric, errors='raise')
    # Отдельные пустоты заполнит Pipeline. Полностью пустая запись не содержит измерений.
    if x.isna().all(axis=1).any() or np.isinf(x.to_numpy()).any():
        raise ValueError('Проверьте пустые строки датчиков и бесконечные значения.')
    # Формируем две колонки, связывая ID с прогнозом для той же строки.
    return pd.DataFrame({'subj_id': ids, 'predict': model.predict(x)})
```

![Выбран файл](../C/3.png)

<a name="s4"></a>


## 4. Разметка страницы
У формы обязательны method="post", enctype="multipart/form-data" и name, совпадающий с ключом request.files. Jinja выбирает содержимое в зависимости от адреса и наличия результата. В таблицу попадает HTML, созданный pandas с экранированием значений. Атрибут download задаёт имя файла. Встраивание base64 удобно для небольших файлов, для больших лучше отдельная выдача через send_file.

```python
PAGE = """
<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Профиль активности</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f5f6;color:#102e40;font:20px/1.5 Segoe UI, sans-serif}
main,nav{max-width:1000px;margin:auto;padding:24px}header{background:#12354a}
nav{display:flex;gap:40px}nav a,nav b{color:white;text-decoration:none}nav b{margin-right:auto}
h1{font-size:44px;line-height:1.15;margin:25px 0}h2{font-size:25px;margin:0 0 12px}
section{background:white;border-radius:16px;padding:26px;margin:20px 0}
button,.action,input::file-selector-button{display:inline-block;background:#006e66;color:white;
font:inherit;text-decoration:none;border:0;padding:12px 22px;border-radius:9px;cursor:pointer}
input{font:inherit;max-width:100%}input::file-selector-button{background:#deefed;color:#08544e;margin-right:18px}
table{width:100%;text-align:left;border-collapse:collapse;margin-bottom:20px}
td,th{padding:9px 14px;border-bottom:1px solid #d6e5e6}th{background:#e2f2ef}
small{color:#486371}strong{color:#a63616}
</style>
<header><nav><b>Профиль активности</b><a href="/">О проекте</a><a href="/predict">Прогноз</a></nav></header>
<main>
{% if request.path == '/' %}
<h1>Как определить движение по датчикам</h1>
<p>Четыре акселерометра измеряют ускорение по трём осям. Датчики закреплены на левом запястье, левом бедре и обеих лодыжках.</p>
<section><h2>Как работает случайный лес</h2>
Модель обучена на записях 25 участников. Пропуски заполняются медианами обучающей выборки. Каждое из 120 деревьев оценивает вероятности классов. Лес усредняет оценки и выбирает самый вероятный класс.</section>
<p>Возможные результаты — ходьба, спуск по лестнице, вождение или другая активность. Подъём исключён при обучении.</p>
<a class="action" href="/predict">Перейти к прогнозу →</a>
{% elif download %}
<h1>Результат · prediction.csv</h1>
<section>{{ table|safe }}<a class="action" download="prediction.csv" href="data:text/csv;base64,{{ download }}">Скачать CSV</a></section>
<small>Показаны первые {{ count }} из {{ total }} строк. Порядок записей сохранён.</small>
{% else %}
<h1>Прогноз активности</h1>
<p>Загрузите CSV с идентификатором subj_id и показаниями четырёх датчиков. Для каждой строки вы получите один прогноз.</p>
<section><h2>Файл измерений</h2>
<form method="post" enctype="multipart/form-data">
<input type="file" name="file" accept=".csv" required>
<button>Получить прогноз</button></form>
<p><small>До 5 МБ · UTF-8 · разделитель запятая или $</small></p>
<strong>{{ error }}</strong></section>
<h2>Обязательные оси в единицах g</h2><p>{{ fields|join(', ') }}</p>
{% endif %}</main></html>
"""
```

<a name="s5"></a>


## 5. Обработчик запроса
При GET отдаём экран, при POST формируем результат. Статус 400 означает ошибку во входных данных. При превышении лимита Flask вернёт 413. Адрес 127.0.0.1 доступен локально. Если порт занят, измените его и в строке запуска, и в адресе браузера.

```python
# Регистрируем адрес приветственной страницы.
@app.route('/')
# GET открывает форму, POST обрабатывает отправленный файл.
@app.route('/predict', methods=['GET', 'POST'])
def page():
    # При открытии страницы данные для прогноза ещё не переданы.
    if request.method == 'GET':
        # Передаём в шаблон список обязательных входных полей.
        return render_template_string(PAGE, fields=fields)
    try:
        # Извлекаем содержимое поля формы file и передаём его функции прогнозирования.
        result = predict_csv(request.files['file'].read())
    # Перехватываем ошибки содержимого файла и отсутствующего поля формы.
    except (ValueError, KeyError) as exc:
        # Показываем причину в форме и возвращаем HTTP-статус ошибки клиента.
        return render_template_string(PAGE, fields=fields, error=str(exc)), 400
    # В ссылку помещаем весь CSV. В браузере для удобства показываем первые восемь строк.
    encoded = base64.b64encode(result.to_csv(index=False).encode()).decode()
    # Преобразуем первые восемь ответов в HTML без индекса pandas.
    return render_template_string(PAGE, table=result.head(8).to_html(index=False),
                                  # Передаём полную выгрузку и фактическое количество показанных записей.
                                  download=encoded, count=min(8, len(result)), total=len(result))


# При импорте для тестирования сервер запускаться не должен.
if __name__ == '__main__':
    # Принимаем подключения только с этого компьютера на порту 5050.
    app.run(host='127.0.0.1', port=5050)

```

![Содержимое CSV](../C/4.png)

<a name="s6"></a>


## 6. Проверка без запуска сервера
Flask test_client передаёт запрос прямо в приложение. Проверяем корректный файл, порядок строк, отказ при потере обязательной оси и отсутствие лишнего столбца индекса. csv хранит текстовые коды, поэтому при повторном чтении явно задаём тип ID.

Представь, что пользователь выбрал файл и нажал кнопку. Тест делает это программно. Сначала проверяем правильный CSV, потом специально портим название одного поля. В первом случае ожидаем прогноз, во втором — сообщение об ошибке.

```python
# run_path загружает функции приложения. test_client передаёт запрос прямо во Flask без отдельного процесса.
from runpy import run_path
from pathlib import Path
from io import BytesIO
import pandas as pd
import re, base64

# Получаем словарь объектов скрипта без запуска слушающего сервера.
service = run_path("C/app.py")
# Создаём клиент, который отправляет запросы прямо в приложение.
client = service["app"].test_client()
# Читаем исходные байты, как при загрузке через форму.
sample = Path("C/example.csv").read_bytes()


# BytesIO позволяет имитировать загруженный файл без записи на диск.
def send(data):
    # Передаём в поле file поток данных и имя файла, которое увидит Flask.
    return client.post("/predict", data={"file": (BytesIO(data), "sample.csv")})


response = send(sample)
# Код 200 подтверждает успешную обработку корректной загрузки.
assert response.status_code == 200
# Внутри ссылки лежит содержимое файла. Берём часть между запятой после base64 и закрывающей кавычкой.
payload = re.search(r'data:text/csv;base64,([^"]+)', response.get_data(as_text=True))[1]
# Превращаем base64 в байты и читаем их как CSV без промежуточного файла.
answer = pd.read_csv(BytesIO(base64.b64decode(payload)), dtype={"subj_id": str})
# Проверяем точный состав и порядок выходных столбцов.
assert list(answer) == ["subj_id", "predict"]
# Сопоставляем последовательности ID, чтобы заметить потерю или перестановку строк.
assert answer.subj_id.equals(pd.read_csv(BytesIO(sample), dtype={"subj_id": str}).subj_id)
# Имитируем отсутствие обязательной оси и ожидаем ответ 400.
assert send(sample.replace(b"lw_x", b"wrong")).status_code == 400
display(answer)
print("Проверки пройдены")
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>subj_id</th>
      <th>predict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>idfc5f05e4</td>
      <td>driving</td>
    </tr>
    <tr>
      <th>1</th>
      <td>idc91a49d0</td>
      <td>other</td>
    </tr>
    <tr>
      <th>2</th>
      <td>id86237981</td>
      <td>other</td>
    </tr>
    <tr>
      <th>3</th>
      <td>id4ea159a8</td>
      <td>descending stairs</td>
    </tr>
  </tbody>
</table>

```text
Проверки пройдены
```

<a name="s7"></a>


## 7. Что показать в презентации
Сохраните четыре состояния в порядке прохождения пользователя. Проверьте читаемость выбранного имени и двух колонок файла. Код сборки слайдов и ZIP приведён в конце [отчёта](Report_01.md). В архив приложения положите исходник, модель со всеми преобразованиями, версии библиотек, образец входа, результат и презентацию.
