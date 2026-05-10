import streamlit as st
import requests
import numpy as np
from PIL import Image
import io
import base64
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time

# ── Конфигурация ──────────────────────────────────────────────────────────────
API_URL = "https://scene-classification-bcyp.onrender.com/predict"

st.set_page_config(
    page_title="Scene Classification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Стили ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0d;
    color: #e8e8e8;
}

.stApp {
    background: #0d0d0d;
}

h1, h2, h3 {
    font-family: 'Space Mono', monospace;
}

/* Заголовок */
.hero {
    text-align: center;
    padding: 2.5rem 0 1.5rem 0;
    border-bottom: 1px solid #2a2a2a;
    margin-bottom: 2rem;
}
.hero h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    letter-spacing: -1px;
    color: #ffffff;
    margin: 0;
}
.hero p {
    color: #666;
    font-size: 0.95rem;
    margin-top: 0.4rem;
    font-family: 'Space Mono', monospace;
}
.accent { color: #00e5a0; }

/* Карточка результата */
.result-card {
    background: #161616;
    border: 1px solid #2a2a2a;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin-bottom: 1rem;
}
.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.4rem;
}
.result-class {
    font-size: 2rem;
    font-weight: 600;
    color: #00e5a0;
    margin: 0;
}
.result-conf {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #888;
    margin-top: 0.2rem;
}

/* Загрузчик */
.upload-hint {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #444;
    text-align: center;
    margin-top: 0.5rem;
}

/* Кнопка */
div.stButton > button {
    width: 100%;
    background: #00e5a0;
    color: #0d0d0d;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 1px;
    border: none;
    border-radius: 8px;
    padding: 0.75rem 1.5rem;
    cursor: pointer;
    transition: all 0.2s;
}
div.stButton > button:hover {
    background: #00ffc3;
    transform: translateY(-1px);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #161616;
    border: 1px dashed #333;
    border-radius: 12px;
    padding: 1rem;
}

/* Разделитель */
hr { border-color: #2a2a2a; }

/* Индикатор статуса API */
.api-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 0.25rem 0.6rem;
    border-radius: 4px;
    margin-left: 0.5rem;
}
.api-ok   { background: #0a2e1f; color: #00e5a0; border: 1px solid #00e5a040; }
.api-err  { background: #2e0a0a; color: #ff5555; border: 1px solid #ff555540; }

/* Прогресс-бар вероятностей */
.prob-row {
    display: flex;
    align-items: center;
    margin-bottom: 0.5rem;
    gap: 0.75rem;
}
.prob-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #aaa;
    width: 110px;
    flex-shrink: 0;
}
.prob-bar-bg {
    flex: 1;
    height: 6px;
    background: #222;
    border-radius: 3px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    background: #00e5a0;
    border-radius: 3px;
    transition: width 0.6s ease;
}
.prob-val {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #555;
    width: 45px;
    text-align: right;
    flex-shrink: 0;
}
</style>
""", unsafe_allow_html=True)

# ── Заголовок ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>SCENE <span class="accent">CLASSIFIER</span></h1>
    <p>Классификация изображений · 4 модели · FastAPI backend</p>
</div>
""", unsafe_allow_html=True)


# ── Проверка доступности API ──────────────────────────────────────────────────
@st.cache_data(ttl=60)
def check_api():
    try:
        r = requests.get(API_URL.replace("/predict", "/"), timeout=5)
        return r.status_code < 500
    except Exception:
        return False


api_ok = check_api()
badge = '<span class="api-badge api-ok">● API онлайн</span>' if api_ok else \
        '<span class="api-badge api-err">● API недоступен</span>'
st.markdown(f"<div style='text-align:right;margin-bottom:1rem'>{badge}</div>",
            unsafe_allow_html=True)


# ── Функция предсказания ──────────────────────────────────────────────────────
def predict(image: Image.Image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    buf.seek(0)
    try:
        t0 = time.time()
        response = requests.post(
            API_URL,
            files={"file": ("image.jpg", buf, "image/jpeg")},
            timeout=30,
        )
        elapsed = time.time() - t0
        if response.status_code == 200:
            return response.json(), elapsed
        else:
            return None, elapsed
    except requests.exceptions.Timeout:
        st.error("⏱ API не ответил за 30 секунд. Возможно, сервер засыпает — попробуй ещё раз.")
        return None, 0
    except Exception as e:
        st.error(f"Ошибка запроса: {e}")
        return None, 0


# ── Основной интерфейс ────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1.4], gap="large")

with col_upload:
    st.markdown("#### 📁 Загрузи изображение")
    uploaded = st.file_uploader(
        "",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        label_visibility="collapsed",
    )
    st.markdown('<p class="upload-hint">JPG · PNG · BMP · TIF</p>',
                unsafe_allow_html=True)

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, use_container_width=True,
                 caption=f"{uploaded.name}  ·  {image.size[0]}×{image.size[1]} px")

        run = st.button("🔍  КЛАССИФИЦИРОВАТЬ")
    else:
        run = False
        st.markdown("""
        <div style="background:#111;border:1px dashed #2a2a2a;border-radius:10px;
                    padding:3rem 1rem;text-align:center;margin-top:0.5rem">
            <div style="font-size:2.5rem;margin-bottom:0.5rem">🖼️</div>
            <div style="font-family:'Space Mono',monospace;font-size:0.75rem;color:#333">
                загрузи файл выше
            </div>
        </div>
        """, unsafe_allow_html=True)

with col_result:
    st.markdown("#### 📊 Результат")

    if uploaded and run:
        with st.spinner("Отправляем на сервер…"):
            result, elapsed = predict(image)

        if result:
            # Определяем поля ответа
            pred_class = result.get("predicted_class") or result.get("class") or \
                         result.get("prediction") or list(result.values())[0]
            probabilities = result.get("probabilities") or result.get("probs") or {}
            confidence = result.get("confidence") or result.get("conf") or \
                         (max(probabilities.values()) if probabilities else None)

            # Основная карточка
            conf_str = f"{confidence * 100:.1f}%" if confidence else "—"
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">предсказанный класс</div>
                <div class="result-class">{pred_class}</div>
                <div class="result-conf">уверенность: {conf_str} &nbsp;·&nbsp;
                    время: {elapsed:.2f}s</div>
            </div>
            """, unsafe_allow_html=True)

            # Распределение вероятностей
            if probabilities:
                st.markdown("**Распределение по классам**")
                sorted_probs = sorted(probabilities.items(),
                                      key=lambda x: x[1], reverse=True)
                for cls, prob in sorted_probs:
                    pct = prob * 100
                    bar_w = int(pct)
                    is_top = cls == pred_class
                    color = "#00e5a0" if is_top else "#333"
                    st.markdown(f"""
                    <div class="prob-row">
                        <div class="prob-label" style="color:{'#fff' if is_top else '#666'}">{cls}</div>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill"
                                 style="width:{bar_w}%;background:{color}"></div>
                        </div>
                        <div class="prob-val">{pct:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Raw JSON (раскрывающийся)
            with st.expander("Raw JSON ответ"):
                st.json(result)

        else:
            st.warning("API не вернул результат. Проверь доступность сервера.")

    else:
        st.markdown("""
        <div style="background:#111;border:1px solid #1e1e1e;border-radius:10px;
                    padding:3rem 1.5rem;text-align:center">
            <div style="font-size:2rem;margin-bottom:0.8rem">⚡</div>
            <div style="font-family:'Space Mono',monospace;font-size:0.75rem;color:#333">
                результат появится здесь
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Подсказка про холодный старт ──────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="font-family:'Space Mono',monospace;font-size:0.7rem;color:#333;text-align:center;padding:0.5rem">
    ℹ️ &nbsp;Бесплатный Render.com засыпает после 15 минут простоя — первый запрос может занять 30–60 секунд.
</div>
""", unsafe_allow_html=True)
