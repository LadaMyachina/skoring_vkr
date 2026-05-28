# Интеллектуальная система оценки кредитных рисков

MVP системы оценки кредитных рисков с применением методов обработки несбалансированных данных. Проект разработан в рамках дипломной работы.

### Установка

1. **Клонируйте репозиторий**:
```bash
git clone <repository-url>
cd vkr
```

2. **Создайте виртуальное окружение** (рекомендуется):
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

3. **Установите зависимости**:
```bash
pip install -r requirements.txt
```

### Запуск приложения

1. **Запуск Flask сервера**:
```bash
python app.py
```

2. **Откройте браузер**:
```
http://localhost:5000
```

Приложение будет доступно по адресу `http://localhost:5000`

## Структура проекта

```
vkr/
├── app.py                     # Точка входа Flask приложения
├── requirements.txt           # Зависимости проекта
├── config/
│   └── config.yaml           # Конфигурация приложения
├── backend/
│   ├── api/
│   │   └── routes.py         # API endpoints
│   ├── database/
│   │   ├── models.py         # SQLAlchemy модели
│   │   └── db.py            # Управление БД
│   └── services/
│       ├── scoring_service.py # Сервис скоринга
│       └── data_service.py   # Сервис работы с данными
├── frontend/
│   ├── templates/            # HTML шаблоны Jinja2
│   └── static/              # CSS, JavaScript
├── models/
│   ├── training/            # Обучение моделей
│   ├── inference/           # Сохраненные модели
│   └── experiments/         # Эксперименты
├── utils/
│   ├── preprocessing.py     # Предобработка данных
│   └── imbalance.py         # Методы балансировки
├── tests/                   # Тесты
├── data/
│   ├── raw/                # Исходные данные
│   ├── processed/          # Обработанные данные
│   └── synthetic/          # Синтетические выборки
└── logs/                   # Логи приложения
```

## API Endpoints

| Метод | Endpoint | Описание |
|-------|----------|----------|
| GET | `/` | Главная страница |
| GET | `/health` | Проверка работоспособности |
| GET | `/scoring/new` | Форма новой заявки |
| POST | `/api/score` | Скоринг клиента |
| GET | `/scoring/result/<id>` | Результат скоринга |
| GET | `/history` | История заявок |
| GET | `/api/export` | Экспорт в CSV |
| GET | `/api/application/<id>` | Получить заявку по ID |


## Технологический стек

- **Backend**: Flask, SQLAlchemy
- **Frontend**: Jinja2, HTML5, CSS3, JavaScript
- **ML**: XGBoost, LightGBM, scikit-learn
- **Data**: pandas, numpy
- **Imbalanced**: imbalanced-learn
- **Interpretability**: SHAP
- **Testing**: pytest