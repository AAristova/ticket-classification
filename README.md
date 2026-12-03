# Классификация обращений в IT-поддержку

Итоговый проект: автоматическое определение категории обращения пользователя по тексту.

## Задача
Многоклассовая классификация текстов (8 категорий): Hardware, HR Support, Access, Miscellaneous, Storage, Purchase, Internal Project, Administrative rights.
Цель: ускорить маршрутизацию заявок в службе поддержки.

## Данные
[IT Service Ticket Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset).
Файл `all_tickets_processed_improved_v3.csv`: 47 837 обращений, колонки `Document` (текст) и `Topic_group` (категория). Пропусков и дубликатов нет. Классы несбалансированы: от 28% (Hardware) до 3.7% (Administrative rights).

## Что сделано
1. EDA: пропуски, распределение классов, длина текстов.
2. Предобработка: нижний регистр, удаление ссылок, e-mail, пунктуации и стоп-слов.
3. TF-IDF внутри `sklearn.pipeline.Pipeline` (без утечки данных), разбиение 80/20 со stratify.
4. Модели: LogisticRegression, LinearSVC, RandomForest и MLP на PyTorch.
5. Логирование экспериментов в MLflow.
6. Оценка: accuracy, F1-macro, F1-weighted, матрицы ошибок, анализ ошибок.

## Запуск
1. Установите Python 3.10+.
2. `pip install -r requirements.txt`
3. Положите `all_tickets_processed_improved_v3.csv` рядом с ноутбуком.
4. Откройте `student_template_v3_filled.ipynb` и выполните Restart and Run All.
5. Эксперименты: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, затем http://127.0.0.1:5000.

## Результаты (тестовая выборка 20%)
| Модель | Accuracy | F1-macro | F1-weighted |
|---|---|---|---|
| LogisticRegression | 0.8505 | 0.8520 | 0.8506 |
| LinearSVC | 0.8518 | 0.8519 | 0.8518 |
| RandomForest | 0.8387 | 0.8404 | 0.8385 |
| PyTorch MLP | 0.8384 | 0.8322 | 0.8381 |

## Выводы
- Лучшая модель: LogisticRegression (F1-macro 0.8520). Практически равна LinearSVC, но проще и даёт вероятности для порога уверенности.
- Хуже всего распознаётся Administrative rights (F1 0.761). Чаще всего путаются Hardware, HR Support и Miscellaneous (например, Hardware → HR Support: 155 случаев).
- Для production подходит как «ассистент оператора» с порогом уверенности; для полной автоматизации качества пока недостаточно.