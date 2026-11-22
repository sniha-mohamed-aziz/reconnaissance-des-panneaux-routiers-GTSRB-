
import json
import time
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase,
)

from src.config import MODEL_PATH, NUM_CLASSES
from src.preprocessing import preprocess_rgb


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SignAI | Reconnaissance routière",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# DESIGN : NAVY / CYAN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #061326;
    --panel: #0b1d34;
    --panel2: #102844;
    --cyan: #19d3f3;
    --blue: #2488ff;
    --text: #edf6ff;
    --muted: #9bb4cf;
    --border: rgba(64, 175, 240, .23);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, #10335a 0%, transparent 38%),
        linear-gradient(145deg, #061326, #07182b 60%, #04101f);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(6, 19, 38, .85);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091a30, #061326);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

.block-container {
    padding-top: 1.7rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

h1, h2, h3 {
    color: var(--text) !important;
    letter-spacing: -.5px;
}

p, label, .stCaption {
    color: var(--muted);
}

.hero {
    padding: 28px 30px;
    border: 1px solid var(--border);
    border-radius: 20px;
    background:
        radial-gradient(circle at 90% 10%, rgba(25,211,243,.13), transparent 35%),
        linear-gradient(120deg, #102844, #08192d);
    margin-bottom: 22px;
}

.hero-kicker {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-size: clamp(27px, 3vw, 39px);
    line-height: 1.18;
    font-weight: 800;
    margin: 10px 0;
    color: #f4f9ff;
}

.hero-title span {
    color: var(--cyan);
}

.hero-description {
    font-size: 15px;
    line-height: 1.7;
    max-width: 750px;
    color: #b7cbe0;
}

.section-card {
    background: linear-gradient(145deg, rgba(16,40,68,.96), rgba(8,25,45,.96));
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 20px;
    margin-bottom: 16px;
}

.section-title {
    font-size: 17px;
    font-weight: 700;
    color: #f0f7ff;
    margin-bottom: 4px;
}

.section-subtitle {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 16px;
}

.metric-card {
    background: linear-gradient(145deg, #102b49, #0a1c32);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 17px;
    min-height: 112px;
}

.metric-label {
    color: #9bb4cf;
    font-size: 12px;
    margin-bottom: 8px;
}

.metric-value {
    color: var(--cyan);
    font-size: 25px;
    font-weight: 800;
    line-height: 1.3;
    overflow-wrap: anywhere;
}

.metric-caption {
    color: #a6bdd5;
    font-size: 11px;
    margin-top: 5px;
}

.status-pill {
    display: inline-block;
    border: 1px solid rgba(25,211,243,.4);
    background: rgba(25,211,243,.09);
    color: #54e7fa;
    padding: 6px 11px;
    border-radius: 100px;
    font-size: 11px;
    font-weight: 700;
}

div.stButton > button,
div.stDownloadButton > button {
    background: linear-gradient(100deg, #12bde9, #2678ff);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
    transition: .2s ease;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border: 1px solid #67eaff;
    color: white;
    filter: brightness(1.12);
}

[data-testid="stFileUploader"] {
    background: rgba(11,29,52,.8);
    border: 1px dashed #238db9;
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stMetric"] {
    background: #0d2340;
    border: 1px solid var(--border);
    padding: 14px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: var(--cyan);
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #13c7ed, #3182ff);
}

hr {
    border-color: var(--border);
}

footer {
    visibility: hidden;
}

@media (max-width: 768px) {
    .hero { padding: 20px; }
    .section-card { padding: 14px; }
    .metric-value { font-size: 21px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# CHARGEMENT DU MODÈLE ET DES CLASSES
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_names():
    path = Path("outputs/class_names.json")
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError):
            pass

    return {str(i): f"Classe GTSRB {i}" for i in range(NUM_CLASSES)}


model = load_model()
names = load_names()

if model is None:
    st.error(f"Modèle introuvable : {MODEL_PATH}")
    st.info("Vérifie la présence du modèle entraîné dans le dossier models.")
    st.stop()


def class_name(class_id):
    return names.get(str(int(class_id)), f"Classe GTSRB {class_id}")


def predict_image(image_rgb):
    """Applique le prétraitement du projet et retourne les scores CNN."""
    x = preprocess_rgb(image_rgb)
    probabilities = model.predict(
        np.expand_dims(x, axis=0),
        verbose=0,
    )[0]
    return probabilities


def metric_card(label, value, caption=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_prediction(probabilities):
    """Affiche la classe dominante et les trois meilleurs scores."""
    top_indices = np.argsort(probabilities)[::-1][:3]
    best = int(top_indices[0])
    confidence = float(probabilities[best])

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">🎯 Résultat de la classification</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.5, 1])

   
    with c1:
        st.markdown(f"### 🚦 {class_name(best)}")
        st.caption(f"Classe prédite : {best}")

        st.progress(float(np.clip(confidence, 0, 1)))

        st.markdown(
            f"**Taux de confiance : {confidence * 100:.2f} %**"
        )


    with c2:
        if confidence >= 0.80:
            st.markdown(
                '<span class="status-pill">Score élevé</span>',
                unsafe_allow_html=True,
            )
        elif confidence >= 0.50:
            st.markdown(
                '<span class="status-pill">Score intermédiaire</span>',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Score faible : vérifie l'image.")

        st.caption(
            "Le score Softmax n'est pas une probabilité calibrée "
            "et ne garantit pas que la prédiction est correcte."
        )

    st.markdown("---")
    st.markdown("**Top 3 des classes prédites**")

    for rank, idx in enumerate(top_indices, start=1):
        idx = int(idx)
        score = float(probabilities[idx])
        col1, col2 = st.columns([3, 1])

        with col1:
            st.write(f"{rank}. {class_name(idx)}")

        with col2:
            st.write(f"**{score * 100:.2f} %**")

        st.progress(float(np.clip(score, 0, 1)))

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# PROCESSEUR CAMÉRA
# =========================================================

class SignCameraProcessor(VideoProcessorBase):
    def __init__(self):
        self.frame_count = 0
        self.last_class = None
        self.last_confidence = 0.0
        self.lock = threading.Lock()

    def recv(self, frame):
        image_bgr = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        # Une inférence toutes les trois images pour limiter la charge.
        if self.frame_count % 3 == 1 or self.last_class is None:
            try:
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                probabilities = predict_image(image_rgb)

                best_class = int(np.argmax(probabilities))
                confidence = float(probabilities[best_class])

                with self.lock:
                    self.last_class = best_class
                    self.last_confidence = confidence

            except Exception:
                # Une erreur ponctuelle ne doit pas arrêter le flux vidéo.
                pass

        with self.lock:
            predicted_class = self.last_class
            confidence = self.last_confidence

        if predicted_class is not None:
            label = class_name(predicted_class)
            text = f"{label} | Score : {confidence * 100:.1f}%"

            cv2.rectangle(
                image_bgr,
                (0, 0),
                (image_bgr.shape[1], 58),
                (8, 25, 43),
                -1,
            )

            cv2.putText(
                image_bgr,
                text[:75],
                (14, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (70, 230, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                image_bgr,
                "Analyse en cours...",
                (14, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

        return frame.from_ndarray(image_bgr, format="bgr24")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🚦 SignAI")
    st.caption("Système intelligent de reconnaissance routière")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Tableau de bord",
            "🖼️ Importer une image",
            "📷 Caméra en direct",
            "📊 Performances",
            "ℹ️ À propos",
        ],
        label_visibility="visible",
    )

    st.markdown("---")
    st.markdown("**État du système**")
    st.markdown(
        '<span class="status-pill">● Modèle chargé</span>',
        unsafe_allow_html=True,
    )
    st.caption("Dataset : GTSRB")
    st.caption(f"Nombre de classes : {NUM_CLASSES}")
    st.caption("Framework : TensorFlow / Keras")

    st.markdown("---")
    st.caption("Projet académique · Vision par ordinateur")


# =========================================================
# EN-TÊTE
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Computer vision · Deep learning</div>
        <div class="hero-title">
            Reconnaissance de <span>panneaux routiers</span>
        </div>
        <div class="hero-description">
            Analyse une image ou utilise la caméra pour classifier
            les panneaux routiers avec un réseau de neurones convolutif
            entraîné sur le dataset GTSRB.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# TABLEAU DE BORD
# =========================================================

if page == "🏠 Tableau de bord":
    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Classes reconnues", str(NUM_CLASSES), "Dataset GTSRB")

    with c2:
        metric_card("Modèle", "CNN", "TensorFlow / Keras")

    with c3:
        metric_card("État", "Opérationnel", "Modèle chargé localement")

    st.markdown("")
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title">⚡ Démarrer une analyse</div>',
            unsafe_allow_html=True,
        )
        st.write(
            "Choisis une image contenant un panneau routier ou "
            "ouvre le mode caméra."
        )

        if st.button("🖼️ Analyser une image", use_container_width=True):
            st.session_state["page"] = "🖼️ Importer une image"
            st.rerun()

        if st.button("📷 Ouvrir la caméra", use_container_width=True):
            st.session_state["page"] = "📷 Caméra en direct"
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title">🧠 Pipeline de traitement</div>',
            unsafe_allow_html=True,
        )
        st.write("1. Acquisition de l'image")
        st.write("2. Prétraitement avec la fonction du projet")
        st.write("3. Inférence du modèle CNN")
        st.write("4. Classe prédite et scores Top 3")
        st.markdown('</div>', unsafe_allow_html=True)

    st.info(
        "Limite actuelle : le CNN classe l'image fournie. "
        "Il ne localise pas automatiquement un panneau dans une "
        "scène routière complète."
    )


# =========================================================
# IMPORT D'IMAGE
# =========================================================

elif page == "🖼️ Importer une image":
    st.markdown("## 🖼️ Analyse d'une image")
    st.caption("Formats acceptés : JPG, JPEG et PNG")

    uploaded = st.file_uploader(
        "Glisse une image ici ou clique pour parcourir",
        type=["jpg", "jpeg", "png", "ppm"],
        key="image_upload",
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            image_rgb = np.asarray(image)

            image_col, info_col = st.columns([1.15, 0.85], gap="large")

            with image_col:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-title">Image source</div>',
                    unsafe_allow_html=True,
                )
                st.image(image, use_container_width=True)
                st.caption(
                    f"Dimensions originales : {image.width} × {image.height} px"
                )
                st.markdown('</div>', unsafe_allow_html=True)

            with info_col:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.markdown(
    "<div class=\"section-title\">Prêt pour l'analyse</div>",
    unsafe_allow_html=True,
)
                st.write(
                    "L'image sera transmise au prétraitement existant, "
                    "puis au modèle CNN."
                )

                analyze = st.button(
                    "🚀 Lancer la classification",
                    use_container_width=True,
                    type="primary",
                )
                st.markdown('</div>', unsafe_allow_html=True)

            if analyze:
                with st.spinner("Analyse de l'image en cours..."):
                    start = time.perf_counter()
                    probabilities = predict_image(image_rgb)
                    elapsed_ms = (time.perf_counter() - start) * 1000

                st.markdown("### Résultats")
                m1, m2, m3 = st.columns(3)

                with m1:
                    metric_card(
                        "Classe prédite",
                        str(class_name(np.argmax(probabilities))),
                        f"ID GTSRB {int(np.argmax(probabilities))}",
                    )

                with m2:
                    metric_card(
                        "Score du modèle",
                        f"{float(np.max(probabilities)) * 100:.2f}%",
                        "Score Softmax",
                    )

                with m3:
                    metric_card(
                        "Temps d'inférence",
                        f"{elapsed_ms:.2f} ms",
                        "Pour cette requête, prétraitement inclus",
                    )

                show_prediction(probabilities)

                with st.expander("Détails techniques"):
                    st.write(f"Forme du tableau RGB : {image_rgb.shape}")
                    st.write(f"Nombre de scores retournés : {len(probabilities)}")
                    st.write(
                        "Le temps affiché mesure l'appel à la fonction "
                        "de prédiction, prétraitement inclus ; il ne "
                        "représente pas le temps complet d'une caméra."
                    )

        except Exception as exc:
            st.error(f"Impossible de traiter cette image : {exc}")


# =========================================================
# CAMÉRA EN DIRECT
# =========================================================

elif page == "📷 Caméra en direct":
    st.markdown("## 📷 Reconnaissance en direct")
    st.write(
        "Autorise l'accès à la caméra dans ton navigateur, puis "
        "présente un panneau devant l'objectif."
    )

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    webrtc_streamer(
        key="traffic-sign-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=SignCameraProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.warning(
        "Le modèle classe l'image entière reçue par la caméra. "
        "Il ne dessine pas de cadre de détection et ne garantit pas "
        "que le panneau est localisé dans la scène."
    )

    st.caption(
        "Si la caméra ne démarre pas, vérifie les autorisations du "
        "navigateur et la configuration réseau/WebRTC. Sur un site "
        "distant, HTTPS est généralement nécessaire pour accéder à la caméra."
    )


# =========================================================
# PERFORMANCES
# =========================================================

elif page == "📊 Performances":
    st.markdown("## 📊 Performances du modèle")
    st.caption("Résultats issus des évaluations précédemment réalisées")

    m1, m2, m3 = st.columns(3)

    with m1:
        metric_card("Accuracy test", "97,91 %", "Jeu de test GTSRB")

    with m2:
        metric_card("Images testées", "12 630", "Test officiel")

    with m3:
        metric_card("Inférence moyenne", "0,29 ms", "Benchmark sur un lot de 256 images")

    st.markdown("### Robustesse aux perturbations")
    st.write(
        "Les scores ci-dessous proviennent des mesures de robustesse "
        "déjà obtenues sur le projet."
    )

    robustness = {
        "Image originale": 97.95,
        "Flou 3×3": 97.15,
        "Flou 5×5": 94.70,
        "Bruit gaussien σ=10": 94.95,
        "Bruit gaussien σ=20": 86.30,
    }

    for label, score in robustness.items():
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(label)
            st.progress(score / 100)
        with col2:
            st.write(f"**{score:.2f} %**")

    st.caption(
        "Le temps d'environ 0,29 ms/image est une mesure d'inférence "
        "sur un lot et ne doit pas être interprété comme le FPS réel "
        "de l'application caméra."
    )

    st.info(
        "Pour compléter l'évaluation, ajoute les courbes d'apprentissage, "
        "la matrice de confusion et les métriques par classe calculées "
        "à partir des résultats réels."
    )


# =========================================================
# À PROPOS
# =========================================================

elif page == "ℹ️ À propos":
    st.markdown("## ℹ️ À propos du projet")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### SignAI — Reconnaissance de panneaux routiers")
    st.write(
        "Application de classification d'images fondée sur un réseau "
        "de neurones convolutif entraîné sur le dataset GTSRB."
    )

    st.markdown("**Technologies**")
    st.write("- Python")
    st.write("- Streamlit pour l'interface")
    st.write("- TensorFlow / Keras pour le CNN")
    st.write("- OpenCV pour le traitement d'images")
    st.write("- WebRTC pour le flux caméra")

    st.markdown("**Prétraitement**")
    st.write(
        "Le prétraitement est délégué à `preprocess_rgb` afin de "
        "conserver la logique définie dans le projet."
    )

    st.markdown("**Limites**")
    st.write(
        "- Classification de l'image, pas détection/localisation automatique."
    )
    st.write(
        "- Les scores du modèle peuvent être affectés par le flou, "
        "le bruit, l'éclairage et la qualité de l'image."
    )
    st.write(
        "- Cette application est un prototype académique et ne doit "
        "pas être utilisée comme système de sécurité routière certifié."
    )
    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# PIED DE PAGE
# =========================================================

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#7896b6; font-size:12px;">
        SignAI · GTSRB · Vision par ordinateur & Deep Learning
        <br>
        Prototype académique — les prédictions doivent être vérifiées.
    </div>
    """,
    unsafe_allow_html=True,
)
