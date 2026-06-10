"""Streamlit UI: вопрос -> фрагменты -> ответ -> источники. (Версия для поиска по ключевым словам)"""

import streamlit as st

from app.config import INDEX_CHUNKS_JSONL, MATRIX_NPZ, TOP_K, VECTORIZER_PKL
from app.generator import ask
from app.prompts import MIN_SCORE
from app.retriever import Retriever

# Демо-запросы (короткие ключевые слова на русском)
DEMO_QUERIES = [
    "Путин",
    "экономика",
    "космонавты МКС",
    "Золушка",  # negative - вымышленный персонаж
]

# CSS для оформления
CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
    }
    .answer-card {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .stTextInput input {
        border-radius: 25px;
        border: 2px solid #e0e0e0;
        padding: 0.5rem 1rem;
    }
    .stTextInput input:focus {
        border-color: #667eea;
    }
</style>
"""


def index_exists() -> bool:
    """Проверяет, собран ли индекс."""
    return all(p.exists() for p in (VECTORIZER_PKL, MATRIX_NPZ, INDEX_CHUNKS_JSONL))


@st.cache_resource
def load_retriever() -> Retriever:
    """Загружает поисковый индекс (кэшируется)."""
    return Retriever()


def _get_score_emoji(score: float) -> str:
    """Возвращает эмодзи в зависимости от оценки релевантности."""
    if score >= 0.3:
        return "🟢"  # зеленый - высокая релевантность
    elif score >= 0.15:
        return "🟡"  # желтый - средняя релевантность
    else:
        return "🔴"  # красный - низкая релевантность


def render_chunk(i: int, src: dict, expanded: bool = True) -> None:
    """Отображает один найденный фрагмент."""
    score = src['score']
    emoji = _get_score_emoji(score)
    
    label = f"{emoji} [{i}] doc_id={src['doc_id']} | score={score:.4f}"
    
    with st.expander(label, expanded=expanded):
        st.markdown(f"**{src['name']}**")
        if src.get('date'):
            st.caption(f"Дата: {src['date']}")
        if src.get('url'):
            st.caption(f"Источник: {src['url']}")
        st.text(src["text"])


def render_fragments(sources: list[dict]) -> None:
    """Отображает список найденных фрагментов."""
    st.markdown("### Найденные фрагменты")
    if not sources:
        st.info("Релевантные фрагменты не найдены.")
        return
    for i, src in enumerate(sources, 1):
        render_chunk(i, src, expanded=src["score"] >= MIN_SCORE)


def render_sources(sources: list[dict]) -> None:
    """Отображает список использованных источников."""
    st.markdown("### Источники")
    if not sources:
        st.info("Источники отсутствуют.")
        return
    for i, src in enumerate(sources, 1):
        render_chunk(i, src, expanded=False)


def main() -> None:
    st.set_page_config(
        page_title="Поиск по новостям Lenta.ru",
        page_icon="📰",
        layout="wide"
    )
    
    st.markdown(CSS, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="main-header">
        <h1>Поиск по новостям Lenta.ru</h1>
        <p>TF-IDF поиск | Новости 2010-2019</p>
    </div>
    """, unsafe_allow_html=True)
    
    if not index_exists():
        st.error(
            "Индекс не найден. Сначала выполните:\n\n"
            "`uv run python scripts/build_index.py`"
        )
        st.stop()
    
    # Боковая панель с демо-запросами
    with st.sidebar:
        st.markdown("### Примеры запросов")
        st.markdown("Нажмите для поиска:")
        
        for q in DEMO_QUERIES:
            if st.button(q, use_container_width=True, key=f"btn_{q}"):
                st.session_state["question"] = q
        
        st.markdown("---")
        st.markdown("### О системе")
        st.info("""
        Поиск работает лучше всего с **ключевыми словами** (имена, темы, термины).
        
        - **Модель:** TF-IDF
        - **Поиск:** Косинусная близость
        - **Данные:** Lenta.ru (1500+ статей, 2010-2019)
        - **Язык:** Русский
        """)
    
    # Основное поле ввода
    st.markdown("### Введите ключевое слово или имя")
    
    question = st.text_input(
        "Поисковый запрос",
        placeholder="Например: Путин новости",
        key="question",
        label_visibility="collapsed"
    )
    
    # Кнопка поиска
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        search_clicked = st.button("Найти", type="primary", use_container_width=True)
    
    # Логика поиска
    if search_clicked and question.strip():
        with st.spinner("Поиск..."):
            result = ask(question.strip(), k=TOP_K, retriever=load_retriever())
        
        render_fragments(result["sources"])
        
        st.markdown("### Ответ")
        st.markdown(f"""
        <div class="answer-card">
            <strong>Ответ системы:</strong><br>
            {result["answer"]}
        </div>
        """, unsafe_allow_html=True)
        
        render_sources(result["sources"])
        
    elif search_clicked and not question.strip():
        st.warning("Пожалуйста, введите ключевое слово или имя для поиска.")


if __name__ == "__main__":
    main()