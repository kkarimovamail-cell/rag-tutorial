# Submission

Заполните файл перед отправкой PR.

## Ссылка на репозиторий с заданием

- Repo URL: https://github.com/kkarimovamail-cell/rag-tutorial

## Автор

- ФИО / ник: Каримова Камила Харисовна (kkarimovamail-cell)

## Комментарий

- ### Данные
- Lenta.ru News Dataset
- 1500 документов (6151 чанков)
- Период: 2010+
- Язык: русский

### Реализовано
- Полный pipeline RAG (ingest → chunking → index → retrieval → UI)
- TF-IDF + Cosine similarity
- Streamlit интерфейс с источниками

### Улучшения
- 🟢🟡🔴 Цветные индикаторы релевантности
- 📅 Отображение даты публикации
- 🔗 Ссылка на источник
- 🇷🇺 Русскоязычный интерфейс
- 📊 Датасет 1500+ новостей

### Тесты
- 15 passed

### Запуск
```bash
uv sync
uv run python scripts/build_index.py
uv run streamlit run app/main.py
