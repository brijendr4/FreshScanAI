from __future__ import annotations

import json
import logging
import sqlite3
from io import BytesIO
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.history import (
    DATABASE_PATH,
    clear_scans,
    delete_scan,
    initialize_database,
    list_scans,
    save_scan,
    scan_count,
)
from src.inference import MANIFEST_PATH, load_models, predict_image


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
logger = logging.getLogger(__name__)
NAVIGATION = (
    "Home",
    "AI Scanner",
    "Results",
    "Dashboard",
    "Scan History",
    "About",
)

st.set_page_config(
    page_title="FreshScanAI",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            --fs-page: #ffffff;
            --fs-surface: #ffffff;
            --fs-text: #202a22;
            --fs-muted: #4b584d;
            --fs-border: #e2e7df;
            --fs-primary: #496b32;
            --fs-tint: #f1f5ec;
            background: var(--fs-page);
            color: var(--fs-text);
            font-family: ui-sans-serif, system-ui, -apple-system,
                BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stAppViewContainer"] {
            background: #ffffff;
        }
        [data-testid="stHeader"],
        [data-testid="stMain"] {
            background: #ffffff;
        }
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1380px;
            padding: 1.5rem clamp(1.25rem, 3.5vw, 3.25rem) 3rem;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {
            display: none;
        }
        div[data-testid="stRadio"] [role="radiogroup"] {
            align-items: center;
            gap: 0.25rem;
        }
        div[data-testid="stRadio"] [role="radiogroup"] label {
            padding: 0.42rem 0.8rem;
            border: 1px solid transparent;
            border-radius: 999px;
            transition: background 120ms ease, border-color 120ms ease;
        }
        div[data-testid="stRadio"] [role="radiogroup"] label:hover {
            background: color-mix(in srgb, var(--fs-primary) 12%, var(--fs-surface));
        }
        div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
            background: color-mix(in srgb, var(--fs-primary) 18%, var(--fs-surface));
            border-color: color-mix(in srgb, var(--fs-primary) 54%, var(--fs-border));
            color: var(--fs-primary);
            font-weight: 700;
        }
        .brand-mark {
            color: var(--fs-text);
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.32rem;
            font-weight: 700;
            letter-spacing: -0.045em;
            white-space: nowrap;
            padding-top: 0.2rem;
        }
        h1, h2, h3, h4 {
            font-family: Georgia, "Times New Roman", serif;
            letter-spacing: -0.035em;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] {
            color: var(--fs-muted);
            line-height: 1.6;
        }
        [data-testid="stSidebar"] h2 {
            color: var(--fs-primary);
            font-family: Georgia, "Times New Roman", serif;
        }
        .hero {
            padding: clamp(1.5rem, 3vw, 2.35rem);
            border: 1px solid var(--fs-border);
            border-radius: 24px;
            background: var(--fs-surface);
            color: var(--fs-text);
            margin: 0.25rem 0 1.5rem;
            box-shadow: 0 12px 32px rgba(32, 42, 34, 0.12);
        }
        .hero h1 {
            color: var(--fs-text);
            font-size: clamp(2rem, 4vw, 3rem);
            line-height: 1.08;
            margin: 0.45rem 0 0.75rem;
            letter-spacing: -0.035em;
        }
        .hero p {
            color: var(--fs-muted);
            font-size: clamp(1rem, 1.6vw, 1.12rem);
            max-width: 720px;
            line-height: 1.6;
            margin-bottom: 0;
        }
        .eyebrow {
            color: var(--fs-primary);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .home-copy {
            min-height: 100%;
            padding: clamp(1.5rem, 3.6vw, 3rem);
            border: 1px solid var(--fs-border);
            border-radius: 24px;
            background: var(--fs-surface);
            color: var(--fs-text);
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 14px 36px rgba(32, 42, 34, 0.12);
        }
        .home-copy .eyebrow {
            color: var(--fs-primary);
        }
        .home-copy h1 {
            color: var(--fs-text);
            font-size: clamp(2.4rem, 5vw, 4.35rem);
            line-height: 0.99;
            margin: 1rem 0;
            max-width: 620px;
        }
        .home-copy h1 em {
            color: var(--fs-primary);
            font-style: italic;
        }
        .home-copy p {
            color: var(--fs-muted);
            font-size: 1.05rem;
            line-height: 1.7;
            max-width: 510px;
        }
        .scan-card-title {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.75rem;
        }
        .scan-card-title h3 {
            margin: 0;
        }
        .status-pill {
            display: inline-block;
            padding: 0.32rem 0.7rem;
            border-radius: 999px;
            background: color-mix(in srgb, var(--fs-primary) 18%, var(--fs-surface));
            color: var(--fs-primary);
            font-size: 0.7rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            white-space: nowrap;
        }
        .section-label {
            color: var(--fs-muted);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        div[data-testid="stMetric"] {
            padding: 1.1rem 1.2rem;
            background: var(--fs-surface);
            border: 1px solid var(--fs-border);
            border-radius: 18px;
            min-height: 105px;
            box-shadow: 0 8px 24px rgba(32, 42, 34, 0.1);
        }
        div[data-testid="stMetric"] label {
            color: var(--fs-muted);
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: var(--fs-text);
            font-weight: 750;
        }
        .small-note {
            color: var(--fs-muted);
            font-size: 0.9rem;
            line-height: 1.5;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 20px;
            border-color: var(--fs-border);
            background: var(--fs-surface);
            box-shadow: 0 8px 28px rgba(32, 42, 34, 0.1);
        }
        [data-testid="stExpander"] {
            border-radius: 16px;
            border-color: var(--fs-border);
            background: var(--fs-surface);
        }
        [data-testid="stFileUploader"] section {
            border: 1px dashed var(--fs-primary);
            border-radius: 16px;
            background: color-mix(in srgb, var(--fs-surface) 80%, var(--fs-tint));
        }
        .stButton > button {
            border-radius: 999px;
            font-weight: 650;
            min-height: 2.8rem;
            transition: transform 120ms ease, box-shadow 120ms ease;
        }
        .stButton > button p {
            color: inherit !important;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(73, 104, 49, 0.14);
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[kind="primary"]:focus-visible {
            background-color: #47652f;
            border-color: #47652f;
            color: #ffffff;
            box-shadow: 0 6px 16px rgba(73, 104, 49, 0.24) !important;
        }
        @media (max-width: 1000px) {
            [data-testid="stAppViewContainer"] .main .block-container {
                padding-top: 1rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
            .home-copy {
                min-height: 0;
                padding: 1.5rem;
            }
            .home-copy h1 {
                font-size: clamp(2.2rem, 8vw, 3.2rem);
            }
            div[data-testid="stRadio"] [role="radiogroup"] {
                flex-wrap: wrap;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navbar() -> str:
    if "navigation" not in st.session_state:
        st.session_state["navigation"] = "Home"

    brand, nav, action = st.columns([1.35, 5.2, 1.1], vertical_alignment="center")
    with brand:
        st.markdown('<div class="brand-mark">🍃 FreshScan AI</div>', unsafe_allow_html=True)
    with nav:
        page = st.radio(
            "Navigate",
            NAVIGATION,
            horizontal=True,
            label_visibility="collapsed",
            key="navigation",
        )
    if page != "AI Scanner":
        st.session_state["scanner_input_mode"] = "Upload photo"
    with action:
        if st.button("＋ New scan", type="primary", key="navbar_new_scan"):
            st.session_state["navigation"] = "AI Scanner"
            st.session_state["scanner_input_mode"] = "Upload photo"
            st.rerun()
    st.divider()
    return page


@st.cache_resource(show_spinner=False)
def get_models(_manifest_modified_ns: int) -> dict[str, dict[str, Any]]:
    return load_models()


def analyze_current_image() -> None:
    image_bytes = st.session_state.get("pending_image_bytes")
    if not isinstance(image_bytes, bytes):
        st.session_state["analysis_error"] = "Select or capture an image first."
        return
    image, validation_error = validate_image(image_bytes)
    if validation_error or image is None:
        st.session_state["analysis_error"] = (
            validation_error or "Could not read the selected image."
        )
        return

    st.session_state.pop("analysis_error", None)
    try:
        result = predict_image(image, get_models(MANIFEST_PATH.stat().st_mtime_ns))
    except Exception:
        logger.exception("Model inference failed.")
        st.session_state["analysis_error"] = (
            "Analysis failed while loading or running the models. "
            "Check the local application logs and model files."
        )
        return

    st.session_state["current_image_bytes"] = image_bytes
    st.session_state["current_scan"] = {
        "result": result,
        "scan_id": None,
        "saved": False,
    }
    try:
        scan_id = save_scan(result)
    except sqlite3.Error:
        logger.exception("Could not save scan result to the local database.")
        st.session_state["analysis_error"] = (
            "Analysis completed, but scan history could not be saved to SQLite. "
            "The result is available for this session only."
        )
    else:
        st.session_state["current_scan"]["scan_id"] = scan_id
        st.session_state["current_scan"]["saved"] = True
    st.session_state["navigation"] = "Results"


def render_hero(title: str, subtitle: str, eyebrow: str = "FRESHSCAN AI") -> None:
    st.markdown(
        f"""
        <section class="hero">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def load_evaluation_reports() -> list[dict[str, Any]]:
    reports = []
    for filename in (
        "recognition_mobilenetv2_metrics.json",
        "recognition_mobilenetv2_augmented_metrics.json",
        "freshness_metrics.json",
        "freshness_mobilenetv2_metrics.json",
    ):
        report_path = MODEL_DIR / filename
        if not report_path.is_file():
            continue
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            st.warning(f"Could not read {filename}: {error}")
            continue
        if not isinstance(report, dict) or not isinstance(
            report.get("test_metrics"), dict
        ):
            st.warning(f"Evaluation report has an unexpected format: {filename}")
            continue
        reports.append(report)
    return reports


def render_home() -> None:
    intro_col, scan_col = st.columns([1.04, 0.96], gap="large", vertical_alignment="center")
    with intro_col:
        st.markdown(
            """
            <section class="home-copy">
                <div class="eyebrow">A FRESH LOOK AT YOUR PRODUCE</div>
                <h1>See your food<br>in a <em>fresh light.</em></h1>
                <p>
                    Get a quick, local AI estimate of what’s in your photo and
                    its visible condition. A simple first step to learn more about each scan.
                </p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Open camera scanner", key="home_camera_link"):
            st.session_state["navigation"] = "AI Scanner"
            st.rerun()
        st.caption("Private by design · your uploaded photo is not stored.")

    with scan_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="scan-card-title">
                    <h3>Scan your produce</h3>
                    <span class="status-pill">RUNS LOCALLY</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Choose one clear photo to get started.")
            uploaded_file = st.file_uploader(
                "Drop a photo or browse",
                type=["jpg", "jpeg", "png"],
                help="JPG or PNG · up to 10 MB",
                key="home_upload",
            )
            selected_image: Image.Image | None = None
            if uploaded_file is not None:
                image_bytes = uploaded_file.getvalue()
                selected_image, image_error = validate_image(image_bytes)
                if image_error:
                    st.error(image_error)
                    st.session_state.pop("pending_image_bytes", None)
                else:
                    st.session_state["pending_image_bytes"] = image_bytes
                    st.image(selected_image, caption="Photo preview", width="stretch")
            st.button(
                "Analyze photo",
                type="primary",
                use_container_width=True,
                disabled=selected_image is None,
                on_click=analyze_current_image,
                key="home_analyze",
            )
            st.caption("Estimates are for information only—not a food-safety test.")

    st.write("")
    reports = load_evaluation_reports()
    recognition_report = next(
        (
            report for report in reports
            if report.get("task") == "recognition"
            and report.get("manifest_file") == "recognition_augmented.csv"
        ),
        None,
    )
    recognition_classes = (
        len(recognition_report.get("classes", [])) if recognition_report else 0
    )
    try:
        total_scans = scan_count()
    except sqlite3.Error:
        logger.exception("Could not read local scan-history statistics.")
        st.error("Could not read local scan-history statistics.")
    else:
        metric_columns = st.columns(3)
        metric_columns[0].metric("Produce labels", recognition_classes or "—")
        metric_columns[1].metric("Local scan history", total_scans)
        metric_columns[2].metric("On-device models", "2")
    st.caption(
        "Model estimates can be wrong and cannot determine whether food is safe to eat."
    )

    st.markdown('<div class="section-label">Made for a simple local workflow</div>', unsafe_allow_html=True)
    feature_columns = st.columns(3)
    feature_columns[0].markdown("### 📷 Capture\nUpload a photo or use your webcam.")
    feature_columns[1].markdown("### 🌿 Get an estimate\nRecognition and visible freshness run on this computer.")
    feature_columns[2].markdown("### 🔒 Keep it local\nOnly result details are saved—not your images.")


def validate_image(data: bytes) -> tuple[Image.Image | None, str | None]:
    if not data:
        return None, "The selected image is empty."
    if len(data) > MAX_IMAGE_BYTES:
        return None, "Image exceeds the 10 MB limit. Choose a smaller image."
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                return None, "Image dimensions exceed the 40-megapixel limit."
            image.load()
            return image.convert("RGB"), None
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ):
        return None, "This file is not a readable image. Try a JPG or PNG file."


def build_ai_explanation(result: dict[str, Any]) -> str:
    recognition = result["recognition"]
    freshness = result["freshness"]
    alternatives = result["recognition_top_predictions"]
    food_label = recognition["label"].replace("_", " ").title()
    food_score = recognition["confidence"] * 100

    if len(alternatives) > 1:
        second_choice = alternatives[1]
        alternate_label = second_choice["label"].replace("_", " ").title()
        alternate_score = second_choice["confidence"] * 100
        recognition_summary = (
            f"The food-recognition model ranked **{food_label}** first "
            f"({food_score:.1f}% model score), followed by **{alternate_label}** "
            f"({alternate_score:.1f}%)."
        )
    else:
        recognition_summary = (
            f"The food-recognition model's top match is **{food_label}** "
            f"({food_score:.1f}% model score)."
        )

    freshness_label = freshness["label"].replace("_", " ").title()
    freshness_score = freshness["confidence"] * 100
    return (
        f"{recognition_summary} The separate freshness model's top class is "
        f"**{freshness_label}** ({freshness_score:.1f}% model score). "
        "These scores summarize the models' rankings; they are not calibrated "
        "probabilities. The classifiers do not provide a reliable explanation "
        "of which specific image details drove either prediction."
    )


def render_scanner() -> None:
    render_hero(
        "Start with a clear photo.",
        "Use an image with one main item, good lighting, and minimal background clutter.",
        "AI SCANNER",
    )
    input_mode = st.radio(
        "Choose how to add a photo",
        ("Upload photo", "Use camera"),
        horizontal=True,
        label_visibility="collapsed",
        key="scanner_input_mode",
    )
    selected_image: Image.Image | None = None
    selected_bytes: bytes | None = None

    if input_mode == "Upload photo":
        uploaded_file = st.file_uploader(
            "Choose a produce image",
            type=["jpg", "jpeg", "png"],
            help="Maximum image size: 10 MB.",
            key="scanner_upload",
        )
        if uploaded_file is not None:
            selected_bytes = uploaded_file.getvalue()
            selected_image, error = validate_image(selected_bytes)
            if error:
                st.error(error)
    else:
        st.caption("Your browser will ask for camera access only when you start the camera.")
        camera_file = st.camera_input(
            "Take a picture",
            help="Choose Allow in your browser prompt to capture an image.",
            key="scanner_camera",
        )
        if camera_file is not None:
            selected_bytes = camera_file.getvalue()
            selected_image, error = validate_image(selected_bytes)
            if error:
                st.error(error)

    if selected_image is not None:
        st.session_state["pending_image_bytes"] = selected_bytes
        st.image(
            selected_image,
            caption=f"Image preview · {selected_image.width} × {selected_image.height}",
            width="stretch",
        )
        st.info("The image will be sent only to the local models on this computer.")
        st.button(
            "Analyze image",
            type="primary",
            on_click=analyze_current_image,
            key="analyze_image",
        )
    elif selected_bytes is None:
        st.session_state.pop("pending_image_bytes", None)
        if input_mode == "Upload photo":
            st.caption("Your selected image preview will appear here.")
    else:
        st.caption("Your selected image preview will appear here.")

    if error_message := st.session_state.get("analysis_error"):
        st.error(error_message)


def render_scan_result(scan: dict[str, Any]) -> None:
    result = scan["result"]
    recognition = result["recognition"]
    freshness = result["freshness"]
    image_bytes = st.session_state.get("current_image_bytes")
    image_col, prediction_col = st.columns([0.85, 1.15], gap="large")
    with image_col:
        with st.container(border=True):
            if image_bytes:
                image, error = validate_image(image_bytes)
                if image is not None and error is None:
                    st.image(image, caption="Analyzed image", width="stretch")
            st.caption("Image stays on this computer; it is not saved to history.")

    with prediction_col:
        food, condition = st.columns(2, gap="medium")
        with food:
            with st.container(border=True):
                st.markdown("#### Food recognition")
                st.metric(
                    "Model suggestion",
                    recognition["label"].replace("_", " ").title(),
                    f"{recognition['confidence'] * 100:.1f}% model score",
                    help="Uncalibrated score; the model can misidentify unfamiliar images.",
                )
        with condition:
            with st.container(border=True):
                st.markdown("#### Freshness estimate")
                freshness_status = result.get("freshness_status", "confident")
                freshness_display = (
                    freshness["label"].replace("_", " ").title()
                    if freshness_status == "confident"
                    else "Needs review"
                )
                st.metric(
                    "Visible condition",
                    freshness_display,
                    f"{freshness['confidence'] * 100:.1f}% model score",
                    help="Uncalibrated score; not a food-safety determination.",
                )

    st.info(
        "These predictions come from separate models trained on different "
        "datasets. A freshness result does not correct the food label, and "
        "either model can be wrong."
    )
    with st.container(border=True):
        st.subheader("AI explanation")
        st.write(build_ai_explanation(result))
        st.caption(
            "This is a summary of the model outputs, not a feature-level "
            "explanation or independent food inspection."
        )
    with st.expander("Other food suggestions", expanded=True):
        for prediction in result["recognition_top_predictions"]:
            label = prediction["label"].replace("_", " ").title()
            score = prediction["confidence"]
            st.progress(score, text=f"{label} · {score * 100:.1f}% model score")
        st.caption("Scores are not calibrated probabilities.")

    saved = scan.get("saved", False)
    scan_id = scan.get("scan_id")
    if saved and scan_id is not None:
        st.caption(f"Saved to local history · Scan #{scan_id}")
    else:
        st.caption("This result is available for this session only.")
    st.caption(
        f"Models: {result['recognition_model']} · {result['freshness_model']}"
    )
    st.warning(
        "This is a visual model estimate only. It cannot detect pathogens or "
        "chemical contamination and cannot determine whether food is safe to eat."
    )


def render_results() -> None:
    render_hero(
        "Your scan results",
        "Review the model's food suggestion, freshness estimate, and alternate matches.",
        "ANALYSIS",
    )
    if error_message := st.session_state.get("analysis_error"):
        st.error(error_message)
    scan = st.session_state.get("current_scan")
    if scan:
        render_scan_result(scan)
    else:
        st.info("No analysis yet. Open AI Scanner and submit an image.")
    st.warning(
        "Visual assessment cannot detect microbial or chemical contamination "
        "or determine whether food is safe to eat."
    )


def render_dashboard() -> None:
    render_hero(
        "Model evaluation dashboard",
        "A view of the current held-out evaluation results—not live scan statistics.",
        "PROJECT DASHBOARD",
    )
    reports = load_evaluation_reports()
    if not reports:
        st.info("Evaluation reports are not available yet.")
        return

    try:
        total_scans = scan_count()
    except sqlite3.Error:
        logger.exception("Could not read scan count from local database.")
        st.error("Could not read local scan-history statistics.")
    else:
        st.metric("Completed local scans", total_scans)

    for report in reports:
        task = report.get("task", "Model")
        metrics = report["test_metrics"]
        counts = report.get("sampling", {}).get("counts", {})
        test_count = counts.get("test", "—")
        model_name = (
            report.get("model_file")
            or report.get("backbone")
            or report.get("model")
        )
        section_name = (
            "Food recognition · combined image sources"
            if report.get("manifest_file") == "recognition_augmented.csv"
            else (
                "Food recognition"
                if task == "recognition"
                else "Freshness classification"
            )
        )
        st.subheader(
            section_name
        )
        st.caption(
            f"Model: {model_name} · Classes: {len(report.get('classes', []))} "
            f"· Held-out test images: {test_count}"
        )
        columns = st.columns(4)
        columns[0].metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.1f}%")
        columns[1].metric(
            "Macro precision", f"{metrics.get('macro_precision', 0) * 100:.1f}%"
        )
        columns[2].metric(
            "Macro recall", f"{metrics.get('macro_recall', 0) * 100:.1f}%"
        )
        columns[3].metric("Macro F1", f"{metrics.get('macro_f1', 0) * 100:.1f}%")
        st.divider()

    st.caption(
        "Metrics are dataset-specific. Real-world performance may differ; "
        "confidence scores are not calibrated."
    )


def render_history() -> None:
    render_hero(
        "Your recent scans",
        "Browse locally saved model results. Images are never stored.",
        "SCAN HISTORY",
    )
    st.caption(f"Local database: {DATABASE_PATH}")
    try:
        scans = list_scans(limit=100)
    except sqlite3.Error:
        logger.exception("Could not load local scan history.")
        st.error("Could not read scan history from the local SQLite database.")
        return
    if not scans:
        st.info("No scans saved yet. Analyze an image to create a history record.")
        return

    st.caption("The last 100 results are shown. Uploaded images are not stored.")
    if st.button("Delete all history", type="secondary"):
        try:
            deleted = clear_scans()
        except sqlite3.Error:
            logger.exception("Could not clear local scan history.")
            st.error("Could not delete scan history from SQLite.")
        else:
            st.success(f"Deleted {deleted} scan record(s).")
            st.rerun()

    for scan in scans:
        food = scan["recognition_label"].replace("_", " ").title()
        condition = scan["freshness_label"].replace("_", " ").title()
        with st.container(border=True):
            food_column, verdict_column, score_column = st.columns([1.7, 1.1, 0.8])
            with food_column:
                st.markdown(f"#### {food}")
                st.caption(
                    f"Scan #{scan['scan_id']} · "
                    f"{scan['created_at'][:19].replace('T', ' ')} UTC"
                )
            with verdict_column:
                st.caption("FRESHNESS MODEL ESTIMATE")
                st.markdown(f"**{condition}**")
            with score_column:
                st.caption("MODEL SCORE")
                st.markdown(f"**{scan['freshness_confidence'] * 100:.1f}%**")

            with st.expander("View scan details"):
                st.write(
                    f"Food suggestion: **{food}** "
                    f"({scan['recognition_confidence'] * 100:.1f}% model score)"
                )
                st.write(
                    f"Freshness estimate: **{condition}** "
                    f"({scan['freshness_confidence'] * 100:.1f}% model score)"
                )
                st.caption(
                    f"Models: {scan['recognition_model']} · {scan['freshness_model']}"
                )
                if st.button("Delete this scan", key=f"delete_scan_{scan['scan_id']}"):
                    try:
                        deleted = delete_scan(scan["scan_id"])
                    except sqlite3.Error:
                        logger.exception(
                            "Could not delete local scan %s.", scan["scan_id"]
                        )
                        st.error("Could not delete this scan from SQLite.")
                    else:
                        if deleted:
                            st.success("Scan deleted.")
                        st.rerun()


def render_about() -> None:
    render_hero(
        "Useful context for every scan.",
        "FreshScan AI explores computer vision for produce recognition and visible condition assessment.",
        "ABOUT THE PROJECT",
    )
    st.subheader("A local computer-vision prototype")
    st.write(
        "FreshScan AI runs two separate image classifiers on this computer. "
        "The recognition model suggests a produce category; the freshness "
        "model returns a visual Healthy or Rotten dataset label. The freshness "
        "model does not decide which food was recognized."
    )

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Food recognition")
            st.write(
                "The MobileNetV2-based classifier compares the uploaded image "
                "with its trained produce classes and ranks likely labels. "
                "Its alternatives are shown so you can see other close matches."
            )
    with right:
        with st.container(border=True):
            st.markdown("#### Freshness estimate")
            st.write(
                "A separate classifier returns one of its two trained labels: "
                "Healthy or Rotten. The result is a visual estimate and is not "
                "a food-quality or safety test."
            )

    manifest_path = MODEL_DIR / "model_manifest.json"
    if not manifest_path.is_file():
        st.warning("The model manifest is not available, so supported labels cannot be listed.")
        manifest = None
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.exception("Could not load the model manifest.")
            st.error(f"Could not read the supported model labels: {error}")
            manifest = None

    if manifest is not None:
        entries = manifest.get("models") if isinstance(manifest, dict) else None
        if not isinstance(entries, list):
            st.warning("The model manifest has no valid model list.")
        else:
            active_models = {
                "recognition": "recognition_mobilenetv2.keras",
                "freshness": "freshness_mobilenetv2.keras",
            }
            labels_by_task: dict[str, list[str]] = {}
            for task, model_file in active_models.items():
                entry = next(
                    (
                        item for item in entries
                        if isinstance(item, dict)
                        and item.get("task") == task
                        and item.get("model_file") == model_file
                    ),
                    None,
                )
                classes = entry.get("classes") if entry else None
                if isinstance(classes, list) and all(
                    isinstance(label, str) and label for label in classes
                ):
                    labels_by_task[task] = classes
                else:
                    st.warning(f"Supported {task} labels are missing from the model manifest.")

            produce_classes = labels_by_task.get("recognition", [])
            freshness_classes = labels_by_task.get("freshness", [])
            metric_columns = st.columns(2)
            metric_columns[0].metric("Recognized produce categories", len(produce_classes))
            metric_columns[1].metric("Freshness labels", len(freshness_classes))
            if produce_classes:
                with st.expander("View all supported produce categories"):
                    st.write(", ".join(label.replace("_", " ").title() for label in produce_classes))
            if freshness_classes:
                st.caption(
                    "Freshness model labels: "
                    + ", ".join(label.replace("_", " ").title() for label in freshness_classes)
                )

    st.subheader("How to get a useful scan")
    st.markdown(
        """
        - Photograph one main item in clear, even lighting.
        - Keep the item in focus and avoid heavy shadows or busy backgrounds.
        - Review the top food matches; choose another photo if the result looks wrong.
        - Use the estimate as a prompt for your own inspection, not as a decision.
        """
    )
    st.subheader("Privacy and limitations")
    st.write(
        "Inference runs locally. Uploaded image bytes are used for the current "
        "scan but are not written to scan history. SQLite stores the predicted "
        "labels, model scores, model names, and timestamp on this computer."
    )
    st.warning(
        "A photograph cannot reveal all causes of spoilage. FreshScan AI does "
        "not detect pathogens, toxins, chemical contamination, or internal "
        "food quality, and it cannot determine whether food is safe to eat."
    )
    st.caption(
        "Scores are uncalibrated model outputs. The app does not generate "
        "feature attribution, and its explanation only summarizes model rankings."
    )


def main() -> None:
    apply_styles()
    try:
        initialize_database()
    except sqlite3.Error:
        logger.exception("Could not initialize the local scan-history database.")
        st.error("Local scan history database is unavailable.")
    page = render_navbar()
    renderers = {
        "Home": render_home,
        "AI Scanner": render_scanner,
        "Results": render_results,
        "Dashboard": render_dashboard,
        "Scan History": render_history,
        "About": render_about,
    }
    renderers[page]()


if __name__ == "__main__":
    main()
