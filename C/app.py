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
