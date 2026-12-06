#!/usr/bin/env python3
"""Streamlit app: upload a surface image, get Crack / No Crack with confidence.

    streamlit run predict_app.py

The prediction logic lives in ``predict.py``; this file is only the interface.
It loads the trained CNN when a ``.keras`` / ``.h5`` model and TensorFlow are
both available, and otherwise falls back to the classical placeholder baseline
in :mod:`crackdet.baseline` -- clearly labelled as a placeholder in the UI, so
nobody mistakes a heuristic for the CNN.

The app never imports TensorFlow unless a model file is actually there.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from crackdet import baseline as baseline_module
from crackdet.config import DEFAULT_CONFIG, MODEL_PATH_ENV
from crackdet.labels import CRACK_LABEL
from crackdet.model import find_model_file
from predict import SOURCE_BASELINE, Prediction, load_predictor, predict_image

APP_TITLE = "Surface Crack Detection"
ACCEPTED_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

#: Palette roles. Light and dark values are declared together and swapped by
#: CSS, so the chart layer is written against roles rather than raw hex.
STYLES = """
<style>
.cd-root {
  --surface-1: #ffffff;
  --text-primary: #191919;
  --text-secondary: #666666;
  --border: rgba(11, 11, 11, 0.10);
  --seq-fill: #257de0;
  --seq-track: #cce3fd;
  --good: #0aac23;
  --good-track: #d5f2da;
  --critical: #dc3c3d;
  --critical-track: #fadcdc;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  color: var(--text-primary);
}
@media (prefers-color-scheme: dark) {
  .cd-root {
    --surface-1: #191919;
    --text-primary: #efefef;
    --text-secondary: #9c9c9c;
    --border: rgba(255, 255, 255, 0.10);
    --seq-fill: #338ced;
    --seq-track: #0e3d7e;
    --good: #0aac23;
    --good-track: #10361a;
    --critical: #dc3c3d;
    --critical-track: #3a1d1e;
  }
}
.cd-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
}
.cd-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 15px;
  font-weight: 600;
  padding: 6px 12px;
  border-radius: 999px;
  color: #ffffff;
}
.cd-chip svg { flex: 0 0 auto; }
.cd-hero {
  font-size: 54px;
  line-height: 1.05;
  font-weight: 650;
  margin: 14px 0 2px;
  letter-spacing: -0.01em;
}
.cd-hero-caption, .cd-meter-caption {
  font-size: 13px;
  color: var(--text-secondary);
}
.cd-meter {
  height: 14px;
  border-radius: 7px;
  overflow: hidden;
  margin: 10px 0 6px;
}
.cd-meter > span {
  display: block;
  height: 100%;
  border-radius: 7px;
}
.cd-row {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 4px 12px;
  font-size: 13px;
  margin-top: 14px;
}
.cd-row .cd-name { color: var(--text-primary); }
.cd-row .cd-value { color: var(--text-secondary); font-variant-numeric: tabular-nums; }
.cd-row .cd-track {
  grid-column: 1 / -1;
  height: 8px;
  border-radius: 4px;
  background: var(--seq-track);
  overflow: hidden;
}
.cd-row .cd-track > span {
  display: block;
  height: 100%;
  border-radius: 4px;
  background: var(--seq-fill);
}
.cd-threshold { font-size: 12px; color: var(--text-secondary); margin-top: 10px; }
</style>
"""

_ICON_CRITICAL = (
    '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true" '
    'fill="currentColor"><path d="M8 1.2 15 14H1L8 1.2Zm0 4.1a.85.85 0 0 0-.85.9'
    'l.2 3.3a.65.65 0 0 0 1.3 0l.2-3.3a.85.85 0 0 0-.85-.9Zm0 5.5a.9.9 0 1 0 0 '
    '1.8.9.9 0 0 0 0-1.8Z"/></svg>'
)
_ICON_GOOD = (
    '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true" '
    'fill="currentColor"><path d="M8 0a8 8 0 1 0 0 16A8 8 0 0 0 8 0Zm3.8 5.9'
    '-4.6 5a.8.8 0 0 1-1.2 0L4.2 9.2a.8.8 0 1 1 1.2-1.1l1.2 1.3 4-4.4a.8.8 0 '
    '1 1 1.2 1.1Z"/></svg>'
)


def chip(label: str, is_crack: bool) -> str:
    """Return the status chip markup: an icon plus a word, never colour alone.

    Args:
        label: The verdict text.
        is_crack: Whether the verdict is a crack.

    Returns:
        An HTML fragment.
    """
    icon = _ICON_CRITICAL if is_crack else _ICON_GOOD
    role = "critical" if is_crack else "good"
    return (
        f'<span class="cd-chip" style="background: var(--{role});">'
        f"{icon}{label}</span>"
    )


def meter(fraction: float, is_crack: bool) -> str:
    """Return a meter: one ratio against the decision threshold.

    Args:
        fraction: The ratio to fill, in ``[0, 1]``.
        is_crack: Whether the verdict is a crack; the fill carries severity and
            the track is a lighter step of the same hue.

    Returns:
        An HTML fragment.
    """
    role = "critical" if is_crack else "good"
    width = max(0.0, min(1.0, float(fraction))) * 100
    return (
        f'<div class="cd-meter" style="background: var(--{role}-track);">'
        f'<span style="width: {width:.1f}%; background: var(--{role});"></span>'
        "</div>"
    )


def feature_meter_list(features: dict[str, float]) -> str:
    """Return a meter list: one row per baseline feature, each against its own
    reference level.

    Args:
        features: A ``BaselineFeatures.as_dict()`` mapping.

    Returns:
        An HTML fragment, or an empty string if there is nothing to show.
    """
    rows = baseline_module.feature_bars(features)
    if not rows:
        return ""
    parts = [
        '<div class="cd-meter-caption" style="margin-top:18px;">'
        "What the heuristic measured, against the level that scores full marks"
        "</div>"
    ]
    for row in rows:
        parts.append(
            '<div class="cd-row">'
            f'<span class="cd-name">{row["name"]}</span>'
            f'<span class="cd-value">{row["value"]:.4f} / {row["reference"]:.3f}</span>'
            f'<span class="cd-track"><span style="width:{row["fill"] * 100:.1f}%"></span></span>'
            "</div>"
        )
    return "".join(parts)


def feature_table(prediction: Prediction) -> pd.DataFrame:
    """Return the prediction's numbers as a table, so nothing is colour-only.

    Args:
        prediction: The prediction to tabulate.

    Returns:
        A two-column data frame of measurement names and values.
    """
    rows: list[dict[str, Any]] = [
        {"Measurement": "P(crack)", "Value": f"{prediction.crack_probability:.4f}"},
        {"Measurement": "Confidence", "Value": f"{prediction.confidence * 100:.1f}%"},
        {"Measurement": "Decision threshold", "Value": f"{prediction.threshold:.2f}"},
        {"Measurement": "Verdict", "Value": prediction.label},
        {"Measurement": "Predictor", "Value": prediction.source},
    ]
    for key, value in prediction.details.items():
        rows.append(
            {
                "Measurement": key.replace("_", " ").capitalize(),
                "Value": f"{value:.4f}" if isinstance(value, float) else str(value),
            }
        )
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def cached_predictor(model_file: str | None, force_baseline: bool) -> tuple[Any, str]:
    """Load the predictor once per model file, instead of per prediction.

    Args:
        model_file: Path of the model file found, or ``None``. It is part of
            the cache key so a newly trained model is picked up on rerun.
        force_baseline: Whether the user asked for the baseline.

    Returns:
        ``(model_or_None, reason)`` from :func:`predict.load_predictor`.
    """
    model, _, reason = load_predictor(
        config=DEFAULT_CONFIG,
        model_path=model_file,
        force_baseline=force_baseline,
    )
    return model, reason


def render_result(prediction: Prediction) -> None:
    """Draw the verdict: a status chip, a hero figure and a meter.

    Args:
        prediction: The prediction to display.
    """
    is_crack = prediction.label == CRACK_LABEL
    percent = prediction.crack_probability * 100
    html = [
        '<div class="cd-root"><div class="cd-card">',
        chip(prediction.label, is_crack),
        f'<div class="cd-hero">{percent:.1f}%</div>',
        '<div class="cd-hero-caption">estimated probability that this surface '
        "is cracked</div>",
        meter(prediction.crack_probability, is_crack),
        f'<div class="cd-threshold">Confidence in the verdict: '
        f"{prediction.confidence * 100:.1f}% &middot; threshold "
        f"{prediction.threshold:.2f}</div>",
    ]
    if prediction.source == SOURCE_BASELINE:
        html.append(feature_meter_list(prediction.details))
    html.append("</div></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(page_title=APP_TITLE, page_icon=None, layout="centered")
    st.markdown(STYLES, unsafe_allow_html=True)

    st.title(APP_TITLE)
    st.caption(
        "Upload a photo of a concrete or metal surface and get a Crack / "
        "No Crack verdict with a confidence score."
    )

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider(
            "Decision threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(DEFAULT_CONFIG.decision_threshold),
            step=0.05,
            help="P(crack) above which the image is called cracked.",
        )
        force_baseline = st.checkbox(
            "Force the classical placeholder",
            value=False,
            help="Ignore any trained model and use the heuristic baseline.",
        )
        found = find_model_file(DEFAULT_CONFIG)
        st.markdown("**Model file**")
        st.code(str(found) if found else "none found", language=None)
        st.caption(
            f"Train with `python crack_detection_cnn.py`, or point "
            f"`{MODEL_PATH_ENV}` at a .keras file."
        )

    model, reason = cached_predictor(str(found) if found else None, force_baseline)
    using_baseline = model is None

    if using_baseline:
        st.warning(
            f"**{baseline_module.BASELINE_NAME}** in use. {reason}\n\n"
            f"{baseline_module.BASELINE_NOTICE}",
            icon=None,
        )
    else:
        st.success(reason, icon=None)

    uploaded = st.file_uploader(
        "Surface image", type=ACCEPTED_TYPES, accept_multiple_files=False
    )

    if uploaded is None:
        st.info(
            "Waiting for an image. Any JPG, PNG, BMP or WebP photo of a "
            "surface will do.",
            icon=None,
        )
        return

    try:
        raw = uploaded.getvalue()
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:  # noqa: BLE001 - a bad upload must not crash the app
        st.error(f"Could not read that file as an image: {exc}", icon=None)
        return

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.image(image, caption=uploaded.name, use_container_width=True)

    with right:
        with st.spinner("Analysing..."):
            prediction = predict_image(
                image,
                model=model,
                config=DEFAULT_CONFIG,
                threshold=threshold,
                force_baseline=using_baseline,
            )
        render_result(prediction)

    if prediction.is_placeholder:
        st.caption(
            "Reminder: the number above comes from the placeholder heuristic, "
            "not from the CNN."
        )

    with st.expander("See the numbers"):
        st.dataframe(feature_table(prediction), hide_index=True, use_container_width=True)
        if prediction.model_path:
            st.caption(f"Model: {Path(prediction.model_path).name}")


if __name__ == "__main__":
    main()
