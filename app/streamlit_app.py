"""Streamlit app for GTSRB Traffic Sign Recognition.

Features:
- Dashboard with real metrics
- Image prediction (top-k)
- Evaluation/metrics display
- Robustness analysis on uploaded image
- Live camera via browser/WebRTC (smartphone through ngrok HTTPS)
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Ensure project root is importable when launched from different CWD
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, get_paths, PROJECT_ROOT as CFG_ROOT  # noqa: E402
from src.predict import Predictor, load_class_names  # noqa: E402
from app.dashboard_ui import render_bmw_cockpit, inject_cockpit_css  # noqa: E402
from datetime import datetime  # noqa: E402

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
    from app.camera import SignVideoProcessor
    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False
    SignVideoProcessor = None
    webrtc_streamer = None
    WebRtcMode = None
    RTCConfiguration = None


st.set_page_config(
    page_title="BMW M Traffic Sign Cockpit - GTSRB",
    page_icon="🚦",
    layout="wide",
)

# Base styles (cockpit styles injected via dashboard_ui)
st.markdown('''
<style>
    .muted { color: #9aa7bd; font-size: 0.92rem; }
    .big { font-size: 1.4rem; font-weight: 700; color: #eef4ff; }
    .kpi { font-size: 1.6rem; font-weight: 700; color: #63d3ff; margin: 0; }
    .kpi-label { font-size: 0.85rem; color: #9aa7bd; margin-bottom: 2px; }
    .small { font-size: 0.82rem; color: #93a6c2; }
    div[data-testid="stMetric"] {
        background: rgba(16, 22, 34, 0.72);
        border: 1px solid rgba(120,150,200,.14);
        border-radius: 14px;
        padding: 10px 12px;
    }
    div[data-testid="stMetric"] label { color: #9fb0c8 !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f2f7ff !important; }
    .stButton>button {
        background: linear-gradient(90deg, #1f4fbf, #2d6bff);
        color: white; border: 1px solid rgba(99,211,255,.25); border-radius: 10px; font-weight: 600;
    }
    .stButton>button:hover { border-color: rgba(99,211,255,.65); box-shadow: 0 0 0 1px rgba(99,211,255,.25); }
</style>
''', unsafe_allow_html=True)
inject_cockpit_css()


@st.cache_resource
def get_predictor(model_path_str: str, cfg_mtime: float):
    cfg = load_config()
    return Predictor(model_path=model_path_str, cfg=cfg)


@st.cache_data
def load_json_if_exists(path_str: str, mtime: float):
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data
def load_csv_if_exists(path_str: str, mtime: float):
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except Exception:
        return 0.0


def find_first_existing(*paths: Path) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def list_available_models(model_dir: Path) -> list[Path]:
    cands = []
    for p in sorted(model_dir.glob("*.pt")):
        cands.append(p)
    for p in sorted(model_dir.glob("*.pth")):
        cands.append(p)
    # legacy keras shown but not loadable by torch predictor
    for p in sorted(model_dir.glob("*.keras")):
        cands.append(p)
    return cands


def metric_card(col, label, value, help_text=""):
    with col:
        st.markdown(
            f"""<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="small">{help_text}</div></div>""",
            unsafe_allow_html=True,
        )


def render_topk_chart(topk):
    df = pd.DataFrame(topk)
    if df.empty:
        return
    df["confidence_pct"] = df["confidence"] * 100
    df = df.sort_values("confidence_pct", ascending=True)
    st.bar_chart(df.set_index("class_name")["confidence_pct"])


def predict_pil(predictor: Predictor, image: Image.Image, top_k: int = 3):
    rgb = np.array(image.convert("RGB"))
    t0 = time.perf_counter()
    res = predictor.predict_image(rgb, top_k=top_k)
    res["inference_ms"] = (time.perf_counter() - t0) * 1000
    return res


def apply_perturbation_rgb(img_rgb: np.ndarray, name: str, value):
    img = img_rgb.copy()
    if name == "brightness":
        factor = float(value)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if name == "blur":
        k = int(value)
        k = k + 1 if k % 2 == 0 else k
        return cv2.GaussianBlur(img, (k, k), 0)
    if name == "noise":
        sigma = float(value)
        rng = np.random.default_rng(42)
        noise = rng.normal(0, sigma, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if name == "contrast":
        factor = float(value)
        mean = np.mean(img.astype(np.float32), axis=(0, 1), keepdims=True)
        return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)
    if name == "jpeg":
        quality = int(value)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return img
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return img


cfg = load_config()
paths = get_paths(cfg)
model_dir = paths["model_dir"]
metrics_dir = paths["metrics_dir"]
figures_dir = paths["figures_dir"]

# Discover models
available_models = list_available_models(model_dir)
torch_models = [p for p in available_models if p.suffix in {".pt", ".pth"}]
legacy_keras = [p for p in available_models if p.suffix == ".keras"]
default_model = torch_models[0] if torch_models else (legacy_keras[0] if legacy_keras else None)

with st.sidebar:
    st.markdown("## 🚦 GTSRB")
    st.caption("Reconnaissance de panneaux routiers")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Prédiction image", "Évaluation", "Robustesse", "Caméra live", "À propos"],
    )
    st.divider()
    model_options = [str(p.relative_to(CFG_ROOT)) if CFG_ROOT in p.parents or p == CFG_ROOT else str(p) for p in available_models]
    if not model_options:
        model_options = ["(aucun modèle trouvé)"]
    selected_model_label = st.selectbox("Modèle", model_options, index=0)
    top_k = st.slider("Top-K", min_value=1, max_value=5, value=int(cfg.get("inference", {}).get("top_k", 3)))
    st.caption(f"Device préféré: {'CUDA si disponible' if True else 'CPU'}")
    st.caption("Pour la caméra smartphone: lancer l'app puis `ngrok http 8501` et ouvrir l'URL HTTPS sur le téléphone.")


predictor = None
predictor_error = None
selected_model_path = None
if available_models and selected_model_label != "(aucun modèle trouvé)":
    selected_model_path = (CFG_ROOT / selected_model_label).resolve()
    if selected_model_path.suffix == ".keras":
        predictor_error = (
            f"Le fichier sélectionné ({selected_model_path.name}) est un ancien modèle Keras. "
            "Le pipeline refactoré utilise PyTorch (.pt). Entraînez un modèle avec `python -m src.train`."
        )
    else:
        try:
            predictor = get_predictor(str(selected_model_path), mtime(Path("config.yaml")))
        except Exception as exc:
            predictor_error = str(exc)

class_names = load_class_names(cfg)

# Shared UI state for cockpit (presentation only; prediction values come from existing backend)
if 'cockpit_last' not in st.session_state:
    st.session_state['cockpit_last'] = {
        'prediction': None,
        'status': 'WAITING',
        'confidence_pct': None,
        'inference_ms': None,
        'model_name': (predictor.model_name if predictor else None),
        'timestamp': None,
        'source': None,
    }
# Keep model name in sync with current selection
st.session_state['cockpit_last']['model_name'] = (predictor.model_name if predictor else st.session_state['cockpit_last'].get('model_name'))

# Compact header (kept minimal to preserve vertical space for cockpit)
st.markdown('<div style="height:2px"></div>', unsafe_allow_html=True)

if page == "Dashboard":
    # BMW M cockpit (shows last real prediction from this session, or WAITING state)
    _last = st.session_state.get('cockpit_last') or {}
    _pred = _last.get('prediction')
    render_bmw_cockpit(
        prediction=_pred,
        status=('DETECTED' if _pred else ('ERROR' if (predictor_error and predictor is None) else 'WAITING')),
        confidence_pct=(float(_pred['confidence']) * 100.0) if _pred else None,
        inference_ms=(float(_pred['inference_ms'])) if (_pred and _pred.get('inference_ms') is not None) else None,
        model_name=(predictor.model_name if predictor else (_last.get('model_name'))),
        model_loaded=(predictor is not None),
        last_update=(_last.get('timestamp') if _pred else None),
        project_root=CFG_ROOT,
    )

    # load real metrics if present
    summary_path = find_first_existing(metrics_dir / "summary.json", CFG_ROOT / "outputs" / "metrics" / "summary.json")
    robustness_path = find_first_existing(metrics_dir / "robustness.csv", CFG_ROOT / "outputs" / "metrics" / "robustness.csv")
    summary = load_json_if_exists(str(summary_path), mtime(summary_path)) if summary_path else None
    rob_df = load_csv_if_exists(str(robustness_path), mtime(robustness_path)) if robustness_path else None

    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Classes", str(cfg["project"].get("num_classes", 43)), "Dataset GTSRB")
    metric_card(c2, "Modèle chargé", (predictor.model_name if predictor else "Aucun"), (selected_model_path.name if selected_model_path else "—"))
    metric_card(c3, "Accuracy test", f"{summary['accuracy']*100:.2f}%" if summary and 'accuracy' in summary else "N/A", "Métrique réelle si disponible")
    metric_card(c4, "Images testées", str(summary.get("images_evaluated", "N/A")) if summary else "N/A", "Test officiel GTSRB")

    with st.expander("Détails projet / métriques (optionnel)", expanded=False):
        left, right = st.columns([1.2, 1])
        with left:
            st.markdown('<div class="card"><h4>État du projet</h4>', unsafe_allow_html=True)
            st.write("- Dataset: GTSRB (43 classes)")
            st.write(f"- Modèle sélectionné: `{selected_model_path.name if selected_model_path else 'aucun'}`")
            st.write(f"- Prédicteur prêt: {'Oui' if predictor else 'Non'}")
            if predictor_error:
                st.warning(predictor_error)
            if summary:
                st.write(f"- Dernière évaluation: `{summary.get('split','?')}` sur `{summary.get('images_evaluated','?')}` images")
                if summary.get("timing"):
                    t = summary["timing"]
                    st.write(f"- Temps moyen inférence: {t.get('mean_seconds_per_image',0)*1000:.2f} ms/image (batch)")
            else:
                st.info("Aucune métrique d'évaluation trouvée. Lancez `python -m src.evaluate` pour générer `results/metrics/summary.json`.")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="card"><h4>Pipeline</h4><div class="muted">Image → RGB/resize 32x32 → CLAHE → normalisation → inférence softmax → Top-K</div></div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="card"><h4>Métriques rapides</h4>', unsafe_allow_html=True)
            if summary:
                m1, m2, m3 = st.columns(3)
                m1.metric("Precision macro", f"{summary.get('precision_macro',0)*100:.2f}%" if 'precision_macro' in summary else "N/A")
                m2.metric("Recall macro", f"{summary.get('recall_macro',0)*100:.2f}%" if 'recall_macro' in summary else "N/A")
                m3.metric("F1 macro", f"{summary.get('f1_macro',0)*100:.2f}%" if 'f1_macro' in summary else "N/A")
            else:
                st.write("Aucune métrique disponible.")
            st.markdown('</div>', unsafe_allow_html=True)
            cm_path = find_first_existing(figures_dir / 'confusion_matrix.png', CFG_ROOT / 'outputs' / 'figures' / 'confusion_matrix.png')
            if cm_path:
                st.image(str(cm_path), caption="Matrice de confusion (dernière évaluation)", use_container_width=True)
elif page == "Prédiction image":
    st.markdown('<div class="card"><h4>Prédiction sur image</h4><div class="muted">Chargez une image PNG/JPG/JPEG/PPM. Le même prétraitement que l\'entraînement est appliqué. Les résultats ci-dessous utilisent la prédiction réelle du modèle.</div></div>', unsafe_allow_html=True)
    if predictor_error:
        st.error(predictor_error)

    up = st.file_uploader("Image de panneau", type=["png", "jpg", "jpeg", "ppm", "bmp"])
    c1, c2 = st.columns([1, 1])
    if up is not None:
        image = Image.open(up).convert("RGB")
        with c1:
            st.image(image, caption=f"Image chargée ({image.size[0]}x{image.size[1]})", use_container_width=True)
        with c2:
            if predictor is None:
                st.warning("Aucun modèle PyTorch chargé.")
            else:
                if st.button("Lancer la prédiction", type="primary", use_container_width=True):
                    res = predict_pil(predictor, image, top_k=top_k)
                    st.session_state['cockpit_last'] = {
                        'prediction': res,
                        'status': 'DETECTED',
                        'confidence_pct': float(res['confidence']) * 100.0,
                        'inference_ms': float(res.get('inference_ms', 0.0)),
                        'model_name': predictor.model_name,
                        'timestamp': datetime.now(),
                        'source': 'image',
                    }
                last = st.session_state.get('cockpit_last') or {}
                if last.get('source') == 'image' and last.get('prediction'):
                    res = last['prediction']
                    st.success(f"Prédiction: {res['class_name']} (classe {res['class_id']})")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Confiance", f"{res['confidence']*100:.2f}%")
                    m2.metric("Classe", str(res['class_id']))
                    m3.metric("Temps", f"{res.get('inference_ms', 0.0):.2f} ms")
                    st.write("Top-K prédictions")
                    top_df = pd.DataFrame(res['top_k'])
                    top_df['confidence_pct'] = (top_df['confidence'] * 100).round(2)
                    st.dataframe(top_df[['class_id','class_name','confidence_pct']], use_container_width=True, hide_index=True)
                    render_topk_chart(res['top_k'])
                    st.caption("Le score softmax n'est pas une probabilité calibrée.")
                else:
                    st.info("Cliquez sur « Lancer la prédiction » pour afficher le résultat dans le cockpit BMW M.")

    # BMW M cockpit (real prediction only; no fake values)
    last = st.session_state.get('cockpit_last') or {}
    cockpit_pred = last.get('prediction') if last.get('source') == 'image' else None
    cockpit_status = 'DETECTED' if cockpit_pred else ('ERROR' if (predictor_error and predictor is None) else 'WAITING')
    render_bmw_cockpit(
        prediction=cockpit_pred,
        status=cockpit_status,
        confidence_pct=(float(cockpit_pred['confidence']) * 100.0) if cockpit_pred else None,
        inference_ms=(float(cockpit_pred['inference_ms'])) if cockpit_pred else None,
        model_name=(predictor.model_name if predictor else (last.get('model_name'))),
        model_loaded=(predictor is not None),
        last_update=(last.get('timestamp') if cockpit_pred else None),
        project_root=CFG_ROOT,
    )
elif page == "Évaluation":
    st.markdown('<div class="card"><h4>Évaluation du modèle</h4><div class="muted">Affiche les métriques réelles générées par <code>python -m src.evaluate</code>.</div></div>', unsafe_allow_html=True)
    summary_path = find_first_existing(metrics_dir / 'summary.json', CFG_ROOT / 'outputs' / 'metrics' / 'summary.json')
    report_path = find_first_existing(metrics_dir / 'classification_report.csv', CFG_ROOT / 'outputs' / 'metrics' / 'classification_report.csv')
    per_class_path = find_first_existing(metrics_dir / f'per_class_accuracy_{predictor.model_name}.csv' if predictor else metrics_dir / 'per_class_accuracy_custom_cnn.csv', metrics_dir / 'per_class_accuracy_resnet18.csv')
    cm_path = find_first_existing(metrics_dir / 'confusion_matrix.png', figures_dir / 'confusion_matrix.png', CFG_ROOT / 'outputs' / 'figures' / 'confusion_matrix.png')
    norm_cm_path = find_first_existing(figures_dir / f'confusion_matrix_normalized_{predictor.model_name}.png' if predictor else figures_dir / 'confusion_matrix_normalized_custom_cnn.png')

    summary = load_json_if_exists(str(summary_path), mtime(summary_path)) if summary_path else None
    if not summary:
        st.warning("Aucun résumé d'évaluation trouvé. Exécutez `python -m src.evaluate --config config.yaml --checkpoint models/best_model.pt`.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{summary['accuracy']*100:.2f}%")
        c2.metric("Precision macro", f"{summary.get('precision_macro',0)*100:.2f}%")
        c3.metric("Recall macro", f"{summary.get('recall_macro',0)*100:.2f}%")
        c4.metric("F1 macro", f"{summary.get('f1_macro',0)*100:.2f}%")
        c5.metric("Top-3", f"{summary.get('top3_accuracy',0)*100:.2f}%")
        st.caption(f"Split: {summary.get('split')} | Images: {summary.get('images_evaluated')} | Modèle: {summary.get('model_name')} | Device: {summary.get('device')}")
        if summary.get('timing'):
            t = summary['timing']
            st.write(f"Inférence moyenne: **{t.get('mean_seconds_per_image',0)*1000:.2f} ms/image** (batch size {t.get('batch_size')}, {t.get('batches_timed')} batches)")

    cols = st.columns(2)
    with cols[0]:
        if cm_path and cm_path.exists():
            st.image(str(cm_path), caption="Matrice de confusion", use_container_width=True)
    with cols[1]:
        if norm_cm_path and norm_cm_path.exists():
            st.image(str(norm_cm_path), caption="Matrice de confusion normalisée", use_container_width=True)
        else:
            loss_path = find_first_existing(figures_dir / 'loss.png', CFG_ROOT / 'outputs' / 'figures' / 'loss.png')
            if loss_path:
                st.image(str(loss_path), caption="Courbe de loss", use_container_width=True)

    report_df = load_csv_if_exists(str(report_path), mtime(report_path)) if report_path else None
    if report_df is not None:
        st.subheader("Classification report")
        st.dataframe(report_df, use_container_width=True)

    if per_class_path and per_class_path.exists():
        pc = pd.read_csv(per_class_path)
        st.subheader("Accuracy par classe (triée)")
        st.dataframe(pc, use_container_width=True, hide_index=True)
        st.caption("Classes les plus difficiles (accuracy la plus faible) en haut du tableau.")

elif page == "Robustesse":
    st.markdown('<div class="card"><h4>Robustesse</h4><div class="muted">Teste l\'impact de perturbations sur une image ou affiche les résultats de robustesse sauvegardés.</div></div>', unsafe_allow_html=True)

    rob_path = find_first_existing(metrics_dir / 'robustness.csv', CFG_ROOT / 'outputs' / 'metrics' / 'robustness.csv')
    rob_df = load_csv_if_exists(str(rob_path), mtime(rob_path)) if rob_path else None
    if rob_df is not None:
        st.subheader("Résultats sauvegardés")
        st.dataframe(rob_df, use_container_width=True, hide_index=True)
        chart_df = rob_df[['condition','accuracy']].copy()
        chart_df['accuracy_pct'] = chart_df['accuracy'] * 100
        st.bar_chart(chart_df.set_index('condition')['accuracy_pct'])
        rob_png = find_first_existing(figures_dir / 'robustness.png', CFG_ROOT / 'outputs' / 'figures' / 'robustness.png')
        if rob_png:
            st.image(str(rob_png), caption="Figure de robustesse", use_container_width=True)
    else:
        st.info("Aucun `results/metrics/robustness.csv` trouvé. Lancez `python -m src.robustness`.")

    st.divider()
    st.subheader("Test interactif sur une image")
    up = st.file_uploader("Image pour test de robustesse", type=["png","jpg","jpeg","ppm","bmp"], key="rob_up")
    if up and predictor:
        image = Image.open(up).convert('RGB')
        base_rgb = np.array(image)
        perturbations = [
            ("original", None),
            ("brightness", 0.7),
            ("brightness", 1.3),
            ("blur", 3),
            ("blur", 5),
            ("noise", 10),
            ("noise", 20),
            ("contrast", 0.7),
            ("contrast", 1.3),
            ("jpeg", 30),
        ]
        rows = []
        cols = st.columns(5)
        for i, (name, value) in enumerate(perturbations):
            pert_img = apply_perturbation_rgb(base_rgb, name, value) if name != 'original' else base_rgb
            res = predictor.predict_image(pert_img, top_k=1)
            label = name if value is None else f"{name}_{value}"
            rows.append({"condition": label, "prediction": res['class_name'], "class_id": res['class_id'], "confidence": res['confidence']})
            with cols[i % 5]:
                st.image(pert_img, caption=f"{label}\n{res['class_id']} ({res['confidence']*100:.1f}%)", use_container_width=True)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    elif up and not predictor:
        st.warning("Chargez un modèle PyTorch pour le test interactif.")

elif page == "Caméra live" or page == "Camera live":
    st.markdown("<div class='card'><h4>Caméra live (smartphone via navigateur)</h4><div class='muted'>Utilisez la caméra du téléphone via le navigateur. Pour WebRTC temps réel, exposez l'app en HTTPS (ngrok). Le mode Photo est un fallback fiable.</div></div>", unsafe_allow_html=True)

    if predictor is None:
        st.error(predictor_error or "Aucun modèle PyTorch chargé. Entraînez ou sélectionnez un modèle .pt.")
    else:
        mode = st.radio("Mode caméra", ["Photo (recommandé, fiable)", "Flux WebRTC (temps réel)"], horizontal=True)

        if mode == "Photo (recommandé, fiable)":
            st.info("Mode scène live: l'app détecte automatiquement une zone de panneau (couleur/forme) puis la classe avec le modèle GTSRB. Vous pouvez aussi forcer un zoom manuel si la détection échoue.")
            auto_detect = st.checkbox("Détection automatique du panneau (recommandé)", value=True, key="cam_auto_detect")
            scan_grid = st.checkbox("Scan grille si détection échoue (plus lent)", value=False, key="cam_scan_grid", help="Teste plusieurs zones de l'image. Peut aider si le panneau n'est pas détecté, mais peut aussi se tromper sur une scène complexe.")
            zoom = st.slider("Zoom cadrage (ROI centrale, fallback)", min_value=1.0, max_value=4.0, value=2.2, step=0.1, help="Utilisé si la détection auto ne trouve pas de panneau, ou si vous désactivez l'auto.")
            cam_img = st.camera_input("Prendre une photo")
            if cam_img is not None:
                image = Image.open(cam_img).convert("RGB")
                image_rgb = np.array(image)
                from src.predict import predict_with_scene_detection
                from src.sign_detector import crop_with_box

                if auto_detect:
                    t0 = time.perf_counter()
                    res = predict_with_scene_detection(
                        predictor, image_rgb, top_k=top_k, max_candidates=6, use_grid_scan=bool(scan_grid)
                    )
                    res.setdefault("inference_ms", (time.perf_counter() - t0) * 1000)
                    box = res.get("box")
                    if box:
                        image_for_model = Image.fromarray(crop_with_box(image_rgb, tuple(box), pad_ratio=0.08))
                    else:
                        # fallback to manual center crop (never full scene)
                        w, h = image.size
                        side = int(min(w, h) / max(1.0, float(zoom)))
                        side = max(32, min(side, w, h))
                        cx, cy = w // 2, h // 2
                        x1 = max(0, cx - side // 2); y1 = max(0, cy - side // 2)
                        x2 = min(w, x1 + side); y2 = min(h, y1 + side)
                        x1 = max(0, x2 - side); y1 = max(0, y2 - side)
                        box = [x1, y1, x2, y2]
                        image_for_model = image.crop((x1, y1, x2, y2))
                        res = predict_pil(predictor, image_for_model, top_k=top_k)
                        res["source"] = "manual_center_crop"
                        res["candidates"] = 0
                else:
                    w, h = image.size
                    side = int(min(w, h) / max(1.0, float(zoom)))
                    side = max(32, min(side, w, h))
                    cx, cy = w // 2, h // 2
                    x1 = max(0, cx - side // 2); y1 = max(0, cy - side // 2)
                    x2 = min(w, x1 + side); y2 = min(h, y1 + side)
                    x1 = max(0, x2 - side); y1 = max(0, y2 - side)
                    box = [x1, y1, x2, y2]
                    image_for_model = image.crop((x1, y1, x2, y2))
                    res = predict_pil(predictor, image_for_model, top_k=top_k)
                    res["source"] = "manual_center_crop"
                    res["candidates"] = 0

                disp = image_rgb.copy()
                if box:
                    cv2.rectangle(disp, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 220, 255), 3)
                    cv2.putText(disp, "Zone analysee", (int(box[0]), max(20, int(box[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
                c1, c2 = st.columns([1, 1])
                with c1:
                    st.image(disp, caption="Photo capturée (zone analysée en bleu)", use_container_width=True)
                    st.image(image_for_model, caption=(f"Zone analysée ({res.get('source','manuel')})"), width=220)
                with c2:
                    src = res.get('source', 'manuel')
                    cands = res.get('candidates', 0)
                    st.caption(f"Source zone: {src} | candidats détectés: {cands}. Si la box est mauvaise: désactivez l'auto et ajustez le zoom, ou rapprochez le panneau.")
                    st.session_state['cockpit_last'] = {
                        'prediction': res, 'status': 'DETECTED',
                        'confidence_pct': float(res.get('confidence', 0.0)) * 100.0,
                        'inference_ms': float(res.get('inference_ms', 0.0)),
                        'model_name': predictor.model_name, 'timestamp': datetime.now(), 'source': 'camera_photo',
                    }
                    st.success(f"Prédiction: {res.get('class_name','?')} (classe {res.get('class_id','?')})")
                    st.metric("Confiance", f"{float(res.get('confidence',0.0))*100:.2f}%")
                    st.metric("Temps", f"{float(res.get('inference_ms',0.0)):.2f} ms")
                    top_df = pd.DataFrame(res['top_k'])
                    top_df["confidence_pct"] = (top_df["confidence"] * 100).round(2)
                    st.dataframe(top_df[["class_id","class_name","confidence_pct"]], use_container_width=True, hide_index=True)
                    render_topk_chart(res["top_k"])
            st.caption("Mode le plus fiable. Important: GTSRB reconnaît un panneau recadré (gros plan). Si le panneau est loin/petit, le résultat sera faux.")
            last = st.session_state.get('cockpit_last') or {}
            cockpit_pred = last.get('prediction') if last.get('source') == 'camera_photo' else None
            render_bmw_cockpit(
                prediction=cockpit_pred,
                status=('DETECTED' if cockpit_pred else 'WAITING'),
                confidence_pct=(float(cockpit_pred['confidence']) * 100.0) if cockpit_pred else None,
                inference_ms=(float(cockpit_pred['inference_ms'])) if cockpit_pred else None,
                model_name=(predictor.model_name if predictor else (last.get('model_name'))),
                model_loaded=(predictor is not None),
                last_update=(last.get('timestamp') if cockpit_pred else None),
                project_root=CFG_ROOT,
            )

        else:
            if not WEBRTC_AVAILABLE:
                st.error("streamlit-webrtc / av non disponible. Installez: `pip install streamlit-webrtc av`.")
                st.info("Utilisez le mode Photo en attendant.")
                render_bmw_cockpit(
                    prediction=None, status="ERROR", confidence_pct=None, inference_ms=None,
                    model_name=(predictor.model_name if predictor else None), model_loaded=(predictor is not None),
                    last_update=None, project_root=CFG_ROOT,
                )
            else:
                st.warning("Le flux WebRTC dépend du navigateur, du réseau et de HTTPS. Le modèle classifie un panneau recadré (pas une scène entière) : centrez le panneau dans le carré et augmentez le zoom.")
                zoom_live = st.slider("Zoom cadrage live (ROI centrale)", min_value=1.0, max_value=4.0, value=2.2, step=0.1, key="zoom_live", help="Plus élevé = cadre plus serré sur le centre (recommandé).")
                rtc_config = RTCConfiguration({
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]},
                        {"urls": ["stun:stun1.l.google.com:19302"]},
                    ]
                })
                try:
                    ctx = webrtc_streamer(
                        key="gtsrb-live",
                        mode=WebRtcMode.SENDRECV,
                        rtc_configuration=rtc_config,
                        video_processor_factory=lambda: SignVideoProcessor(
                            predictor=predictor,
                            frame_skip=int(cfg.get("camera", {}).get("frame_skip", 3)),
                            top_k=top_k,
                            max_width=int(cfg.get("camera", {}).get("max_width", 640)),
                            zoom=float(st.session_state.get("zoom_live", 2.2)),
                        ),
                        media_stream_constraints={"video": {"facingMode": {"ideal": "environment"}, "width": {"ideal": 1280}}, "audio": False},
                        async_processing=True,
                    )

                    def _render_live_status():
                        last = err = infer_ms = None
                        if ctx and ctx.video_processor:
                            try:
                                ctx.video_processor.set_zoom(float(st.session_state.get("zoom_live", zoom_live)))
                            except Exception:
                                pass
                        if ctx and ctx.state.playing and ctx.video_processor:
                            last, err, infer_ms = ctx.video_processor.get_last_result()
                            if err:
                                st.warning(f"Erreur de prédiction: {err}")
                            if last:
                                conf = float(last.get('confidence', 0.0))
                                st.write(f"Dernière prédiction: **{last.get('class_name','?')}** ({conf*100:.2f}%) - {float(infer_ms or 0.0):.1f} ms")
                                topk = last.get("top_k", []) or []
                                if len(topk) >= 2:
                                    c1c = float(topk[0].get('confidence',0.0))
                                    c2c = float(topk[1].get('confidence',0.0))
                                    if (c1c - c2c) < 0.15:
                                        st.warning("Prédiction ambiguë (top-2 proches). Rapprochez-vous, stabilisez le téléphone, et confirmez avec le mode Photo.")
                                if conf < 0.60:
                                    st.info("Confiance faible en live: panneau plus proche, plus net, mieux éclairé (éviter écran smartphone).")
                                st.dataframe(pd.DataFrame(topk), use_container_width=True, hide_index=True)
                                st.session_state['cockpit_last'] = {
                                    'prediction': last, 'status': 'DETECTED',
                                    'confidence_pct': float(last.get('confidence', 0.0)) * 100.0,
                                    'inference_ms': float(infer_ms or 0.0),
                                    'model_name': predictor.model_name, 'timestamp': datetime.now(), 'source': 'camera',
                                }
                        cockpit_pred = last if last else None
                        cockpit_status = 'DETECTED' if cockpit_pred else ('ERROR' if err else 'WAITING')
                        render_bmw_cockpit(
                            prediction=cockpit_pred,
                            status=cockpit_status,
                            confidence_pct=(float(cockpit_pred.get('confidence', 0.0)) * 100.0) if cockpit_pred else None,
                            inference_ms=(float(infer_ms)) if (cockpit_pred and infer_ms is not None) else None,
                            model_name=(predictor.model_name if predictor else None),
                            model_loaded=(predictor is not None),
                            last_update=(datetime.now() if cockpit_pred else None),
                            project_root=CFG_ROOT,
                        )
                        if ctx and ctx.state.playing:
                            st.caption("Mise à jour automatique du cockpit pendant le flux live.")

                    # Auto-refresh so the cockpit updates when the video processor detects a sign.
                    if hasattr(st, "fragment"):
                        @st.fragment(run_every=1)
                        def _live_cockpit_fragment():
                            _render_live_status()
                        _live_cockpit_fragment()
                    else:
                        _render_live_status()
                except Exception as exc:
                    st.error(f"Erreur WebRTC: {exc}")
                    st.info("Basculez sur le mode Photo, qui fonctionne sans WebRTC.")
                    render_bmw_cockpit(
                        prediction=None, status="ERROR", confidence_pct=None, inference_ms=None,
                        model_name=(predictor.model_name if predictor else None), model_loaded=(predictor is not None),
                        last_update=None, project_root=CFG_ROOT,
                    )
    with st.expander("Guide ngrok (Windows)"):
        st.markdown("""
1. Installez ngrok: `winget install ngrok.ngrok` ou https://ngrok.com/download
2. Configurez le token: `ngrok config add-authtoken <VOTRE_TOKEN>`
3. Lancez Streamlit (PC): `streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501`
4. Lancez ngrok (autre terminal): `ngrok http 8501`
5. Ouvrez l'URL **HTTPS** ngrok sur le smartphone.
6. Autorisez la caméra dans le navigateur mobile.
7. Onglet **Caméra live** > mode Photo (fiable) ou WebRTC > Start.

Dépannage:
- **Caméra bloquée**: permissions navigateur/site; HTTPS obligatoire (ngrok OK).
- **WebRTC ne démarre pas**: utiliser le mode Photo; vérifier VPN/firewall/réseau; essayer Chrome mobile.
- **Lenteur**: augmenter `camera.frame_skip` dans `config.yaml`, réduire `camera.max_width`.
- **Modèle absent**: `python -m src.train --model custom_cnn`.
- **Ngrok**: URL change à chaque redémarrage en plan gratuit.
""")


elif page == "À propos" or page == "A propos":
    st.markdown('<div class="card"><h4>À propos</h4>', unsafe_allow_html=True)
    st.write("Projet académique de reconnaissance de panneaux routiers (GTSRB, 43 classes).")
    st.write("**Stack:** PyTorch, torchvision, OpenCV, scikit-learn, Streamlit, streamlit-webrtc.")
    st.write("**Modèles:** CNN personnalisé et ResNet18 (transfert).")
    st.write("**Limites:** classification d'image unique (pas de détection/localisation multi-panneaux), sensibilité aux conditions réelles, scores softmax non calibrés.")
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><h4>Reproductibilité</h4><div class="muted">Config centralisée dans <code>config.yaml</code>, seed, split stratifié train/val, test officiel GTSRB séparé.</div></div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("Prototype académique - GTSRB Traffic Sign Recognition. Vérifier les prédictions avant usage.")
