"""Sample-only Streamlit research dashboard for the calibrated GRID pilot."""

import json
import logging
import os
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from forensicml.ctc import SYMBOLS, decode
from forensicml.runtime import (
    digest, frames_tensor, load_calibration, load_model, model_log_probabilities, prediction_decision,
)
from forensicml.vision import FPS, MouthExtractor, VisualEvidenceError, decode_video

TITLE = "ForensicML-01"
GRID = "https://doi.org/10.5281/zenodo.3625687"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
CPU = torch.device("cpu")
CSS = """
<style>
.stApp {background: #f5f5f3; color: #181818;}
[data-testid="stHeader"] {background: #f5f5f3;}
[data-testid="stMainBlockContainer"] {max-width: 1240px; padding-top: 3.25rem;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #d8d8d3; padding: 1rem;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
[data-testid="stTab"] {font-weight: 650; padding-inline: 1.2rem;}
[data-testid="stVideo"] {background: #171717; border-radius: 2px;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #fff;}
.st-key-run button {background: #1a1a1a; border: 1px solid #1a1a1a; color: #fff;}
.st-key-run button:hover {background: #393939; border-color: #393939; color: #fff;}
.dashboard-heading {border-top: 3px solid #181818; padding: 1.25rem 0 0.8rem;}
.dashboard-heading h1 {margin: 0; padding: 0.2rem 0 0.5rem; font-size: clamp(2rem,5vw,3.65rem);
                      letter-spacing: -0.055em; line-height: 1.06;}
.dashboard-heading p {color: #4d4d4d; margin: 0; max-width: 47rem; font-size: 1.02rem;}
.dashboard-heading .project {font-family: monospace; font-size: 0.81rem; letter-spacing: 0.07em; color: #333;}
.dashboard-source {border-top: 1px solid #dadad5; margin-top: 2rem; padding-top: 1rem;}
</style>
"""
STAGES = {
    "frames": "Decode silent frames",
    "landmarks": "Find mouth landmarks",
    "crops": "Align and crop mouth regions",
    "model": "Normalize crops and run the CNN + BiLSTM",
    "ctc": "Run CTC prefix beam search",
    "decision": "Apply validation calibration and abstention",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def asset_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Required deployment file unavailable: {name}")
    return path


@st.cache_data(show_spinner=False)
def read_assets(root):
    catalog = read_json(root / "catalog.json")
    if not catalog["samples"]:
        raise ValueError("The approved GRID sample catalog is empty")
    for filename, expected in catalog["sha256"].items():
        if digest(asset_file(root, filename), "sha256") != expected:
            raise ValueError(f"Checksum mismatch: {filename}")
    required = {"pilot.pt", "calibration.json", "yunet.onnx", "metrics.json", "comparison.csv", "robustness.json"}
    approved = set(catalog["sha256"])
    for sample in catalog["samples"]:
        required.update((sample["inference"], sample["preview"]))
    if not required <= approved:
        raise ValueError("The public catalog contains unverified deployment files")
    return catalog["samples"], read_json(root / "metrics.json"), read_json(root / "robustness.json")


@st.cache_resource(show_spinner=False)
def load_pilot(root):
    # Bound inference CPU use on the free tier and share one read-only checkpoint.
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    checkpoint = root / "pilot.pt"
    calibration = load_calibration(checkpoint, root / "calibration.json")
    model, _ = load_model(checkpoint, CPU)
    return model, calibration


def run_clip(root, sample, progress):
    """Run the checked checkpoint on one allowlisted clip and retain inspectable evidence."""
    model, calibration = load_pilot(root)
    detector = MouthExtractor(root / "yunet.onnx")
    started = time.perf_counter()
    try:
        mouth = detector.video(asset_file(root, sample["inference"]), trace=True, progress=progress)
    except VisualEvidenceError as error:
        return {"sentence": None, "confidence": 0.0, "abstained": True, "reason": str(error),
                "ms": (time.perf_counter() - started) * 1000}, None, None, []
    progress("model", 0, 1)
    log_probs = model_log_probabilities(model, mouth.crops, CPU)
    progress("model", 1, 1)
    progress("ctc", 0, len(log_probs))
    lengths = []
    decoded, score = decode(log_probs, calibration["decoder"], calibration["width"],
                            progress=lambda count, total: progress("ctc", count, total),
                            diagnostics=lengths.append)
    progress("decision", 0, 1)
    decision = prediction_decision(decoded, score, mouth.quality, calibration)
    if decision["abstained"] and calibration["threshold"] is None:
        decision["reason"] = "Validation did not yield an acceptance threshold for this checkpoint."
    decision["ms"] = (time.perf_counter() - started) * 1000
    progress("decision", 1, 1)
    return decision, mouth, np.exp(log_probs), lengths


def rate(value):
    return f"{value:.1%}" if value not in (0, 1) else f"{value:.0%}"


def symbol(token):
    return {0: "Blank", 1: "Space"}.get(int(token), SYMBOLS[token])


@st.cache_data(max_entries=12, show_spinner=False)
def preview_frame(path, frame):
    # Decode on demand and cache only individual inspected frames across sessions.
    return decode_video(path)[frame]


def preprocessing(path, mouth, frame):
    source = preview_frame(path, frame)
    overlay = source.copy()
    points = mouth.positions[frame].reshape(2, 2).round().astype(int)
    for point in points:
        cv2.circle(overlay, tuple(point), 6, (12, 12, 12), -1, cv2.LINE_AA)
        cv2.circle(overlay, tuple(point), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(overlay, tuple(points[0]), tuple(points[1]), (255, 255, 255), 1, cv2.LINE_AA)
    left, center, right = st.columns(3)
    left.image(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), caption="Decoded frame", width="stretch")
    label = "Detected corners" if frame in mouth.detected_frames else "Interpolated corners"
    center.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption=label, width="stretch")
    crop = cv2.resize(mouth.crops[frame], (256, 128), interpolation=cv2.INTER_NEAREST)
    right.image(crop, caption="Aligned 32 × 64 grayscale crop", width="stretch")
    pixels = frames_tensor(mouth.crops[frame:frame + 1])[0, 0].numpy()
    st.caption(f"Model input at {frame / FPS:.2f} s · normalized range {pixels.min():.3f} to {pixels.max():.3f}")
    with st.expander("Inspect normalized pixels"):
        rows, columns = np.indices(pixels.shape)
        table = pd.DataFrame({"x": columns.ravel(), "y": rows.ravel(), "value": pixels.ravel()})
        chart = alt.Chart(table).mark_rect().encode(
            x=alt.X("x:O", title="Column", axis=alt.Axis(labelOverlap=True)),
            y=alt.Y("y:O", title="Row", axis=alt.Axis(labelOverlap=True)),
            color=alt.Color("value:Q", title="Input value", scale=alt.Scale(domain=[-1, 1], range=["#141414", "#fafafa"])),
            tooltip=[alt.Tooltip("x:O"), alt.Tooltip("y:O"), alt.Tooltip("value:Q", format=".3f")],
        ).properties(height=180)
        st.altair_chart(chart, width="stretch")


def ctc_view(probabilities, lengths, frame):
    st.subheader("CTC decoding")
    st.caption("Frame probabilities and the leading beam prefix length come from this inference run. "
               "The prefix length counts emitted symbols before the acceptance decision.")
    time_axis = np.arange(len(probabilities)) / FPS
    table = pd.DataFrame({"Second": time_axis, "Blank probability": probabilities[:, 0]})
    cursor = alt.Chart(pd.DataFrame({"Second": [frame / FPS]})).mark_rule(strokeDash=[5, 4], color="#777").encode(x="Second:Q")
    line = alt.Chart(table).mark_line(color="#171717").encode(
        x=alt.X("Second:Q", title="Time (s)"), y=alt.Y("Blank probability:Q", scale=alt.Scale(domain=[0, 1])),
        tooltip=["Second:Q", alt.Tooltip("Blank probability:Q", format=".2%")],
    )
    a, b = st.columns([3, 2])
    a.altair_chart((line + cursor).properties(height=170), width="stretch")
    top = np.argsort(-probabilities[frame], kind="stable")[:5]
    b.dataframe(
        pd.DataFrame({"Symbol": [symbol(token) for token in top],
                      "Probability": [f"{probabilities[frame, token]:.2%}" for token in top]}),
        width="stretch", hide_index=True,
    )
    if lengths:
        trace = pd.DataFrame({"Second": time_axis, "Prefix length": lengths})
        leader = alt.Chart(trace).mark_line(color="#171717", interpolate="step-after").encode(
            x=alt.X("Second:Q", title="Time (s)"),
            y=alt.Y("Prefix length:Q", title="Leading prefix length (symbols)", scale=alt.Scale(zero=True)),
            tooltip=["Second:Q", "Prefix length:Q"],
        )
        st.altair_chart((leader + cursor).properties(height=140), width="stretch")


def demonstration(root, samples):
    st.header("Interactive demonstration")
    st.caption("Choose a held-out GRID clip and run it through the released pilot checkpoint.")
    by_id = {sample["id"]: sample for sample in samples}
    control, action = st.columns([3, 1], vertical_alignment="bottom")
    selected = control.selectbox("Approved benchmark clip", list(by_id),
                                 format_func=lambda sample_id: by_id[sample_id]["label"])
    sample = by_id[selected]
    run = action.button("Run inference", key="run", type="primary", width="stretch")
    if run:
        st.session_state.pop("analysis", None)
        with st.status("Running visual inference", expanded=True) as status:
            progress_bar = st.progress(0, text="Loading the calibrated checkpoint")

            def update(stage, count, total):
                # The bar represents completed stages and concrete work within that stage.
                number = list(STAGES).index(stage)
                fraction = count / total if total else 0
                suffix = f" · {count}/{total}" if total and total > 1 else ""
                progress_bar.progress((number + fraction) / len(STAGES), text=STAGES[stage] + suffix)

            try:
                outcome = run_clip(root, sample, update)
            except (OSError, RuntimeError, ValueError, cv2.error):
                status.update(label="Inference unavailable", state="error", expanded=False)
                st.error("The sample or model could not be processed. Retry after the deployment assets are checked.")
            else:
                st.session_state["analysis"] = selected, outcome
                state = "complete" if outcome[1] is not None else "error"
                status.update(label="Processing complete" if state == "complete" else "Visual evidence unavailable",
                              state=state, expanded=False)
    video, decision_box = st.columns([3, 2], gap="large")
    with video:
        st.subheader("Silent benchmark video")
        st.video(str(asset_file(root, sample["preview"])), format="video/mp4")
        st.caption("GRID speaker S04 · held-out test recording")
    with decision_box:
        st.subheader("Model decision")
        current = st.session_state.get("analysis")
        if current is None or current[0] != selected:
            st.info("Run inference to inspect the model decision and intermediate evidence.")
        else:
            decision, mouth, posterior, lengths = current[1]
            if decision["abstained"]:
                st.warning(f"Abstained. {decision['reason']}")
            else:
                st.write(decision["sentence"])
            c, t = st.columns(2)
            c.metric("Exact-match confidence", rate(decision["confidence"]))
            t.metric("Inference latency", f"{decision['ms']:.0f} ms")
            st.caption("Latency covers frame decoding through the calibration decision on this host.")
        st.markdown("**Reference transcript**")
        st.write(sample["text"])
    if current is None or current[0] != selected or mouth is None:
        return
    st.divider()
    st.subheader("Frame-by-frame preprocessing")
    frame = st.slider("Model frame", 1, len(mouth.crops), 1, key=f"frame-{selected}") - 1
    st.caption(f"{len(mouth.crops)} frames at {FPS} Hz · {mouth.quality:.0%} sampled landmark coverage")
    preprocessing(asset_file(root, sample["inference"]), mouth, frame)
    ctc_view(posterior, lengths, frame)


def research_results(root, metrics, robustness):
    st.header("Experimental results")
    count = metrics["conditions"]["clean"]["count"]
    st.write(f"The longer-trained CNN + BiLSTM used beam width {metrics['beam_width']} and "
             f"the epoch-{metrics['best_epoch']} checkpoint selected on validation. "
             f"Clean scores use all {count} clips from held-out speaker S04.")
    comparison = pd.read_csv(root / "comparison.csv")
    columns = ["protocol", "architecture", "decoder", "count", "wer", "cer", "exact_match", "coverage"]
    comparison = comparison[columns].rename(columns={
        "protocol": "Protocol", "architecture": "Architecture", "decoder": "Decoder", "count": "Test clips",
        "wer": "WER", "cer": "CER", "exact_match": "Exact match", "coverage": "Coverage",
    })
    for column in ["WER", "CER", "Exact match", "Coverage"]:
        comparison[column] = comparison[column].map(rate)
    st.subheader("Architecture and decoder ablations")
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.subheader("Video degradation")
    conditions = {"clean": "Clean", "resolution": "Low resolution", "blur": "Motion blur", "noise": "Gaussian noise",
                  "illumination": "Poor illumination", "compression": "Compression", "fps": "Reduced frame rate",
                  "occlusion": "Mouth occlusion"}
    rows = pd.DataFrame([{"Condition": conditions[key], "WER": result["wer"], "CER": result["cer"]}
                         for key, result in robustness["conditions"].items()])
    table = rows.melt(id_vars="Condition", var_name="Metric", value_name="Error rate")
    chart = alt.Chart(table).mark_bar().encode(
        y=alt.Y("Condition:N", sort=list(conditions.values()), title=None),
        x=alt.X("Error rate:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        yOffset="Metric:N", color=alt.Color("Metric:N", scale=alt.Scale(range=["#858585", "#1b1b1b"])),
        tooltip=["Condition:N", "Metric:N", alt.Tooltip("Error rate:Q", format=".1%")],
    ).properties(height=280)
    st.altair_chart(chart, width="stretch")
    st.caption("Each degradation was applied to the same 24 S04 clips. Small CER differences are uncertain at this sample size.")


def methods():
    st.header("Model architecture and mathematical foundations")
    first, second = st.columns([2, 1], gap="large")
    with first:
        st.subheader("Visual speech pipeline")
        st.code("Video → 25 Hz frames → mouth landmarks → 32 × 64 crops\n"
                "      → spatial CNN → bidirectional LSTM → 38 symbols → CTC", language=None)
        st.write("Two mouth corners determine a rotation, scale, and center. The spatial CNN encodes each crop. "
                 "The bidirectional LSTM uses context from both sides of each frame.")
        st.latex(r"x = p/127.5 - 1,\quad p\in[0,255],\quad x\in[-1,1]")
        st.write("CTC scores a candidate by summing the probabilities of every frame path that collapses to it. "
                 "The collapse merges consecutive repeated symbols and removes blanks. Prefix beam search keeps "
                 "separate blank-ending and nonblank-ending probabilities.")
        st.latex(r"P(y\mid x)=\sum_{\pi:\,\mathcal{B}(\pi)=y}\prod_{t=1}^{T}P(\pi_t\mid x)")
        st.write("Character and word error rates count inserted, deleted, and substituted units relative to the reference.")
        st.latex(r"\mathrm{ER}=(S+D+I)/N")
        st.write("Validation maps the CTC score to an estimated exact-match probability. "
                 "The acceptance rule requires adequate landmark coverage and a validation-supported threshold.")
    with second:
        st.subheader("Research limitations")
        st.markdown("- GRID uses a restricted English vocabulary and fixed sentence structure.\n"
                    "- Different sounds can produce similar mouth movements.\n"
                    "- The pilot generalization test covers one held-out speaker and 24 clips.\n"
                    "- Estimates are uncertain and unsuitable as verified forensic evidence.")
        st.subheader("Research sources")
        st.markdown(f"[GRID corpus and recordings]({GRID})  \n"
                    "[Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf)  \n"
                    "[LipNet](https://arxiv.org/abs/1611.01599)")


def main():
    st.set_page_config(page_title=f"{TITLE} · Visual speech research", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    root = Path(os.environ.get("FORENSICML_PUBLIC_ASSETS", Path(__file__).with_name("assets"))).resolve()
    st.markdown("""<header class="dashboard-heading">
        <div class="project">FORENSICML-01 / GRID RESEARCH DEMONSTRATION</div>
        <h1>Visual speech reconstruction</h1>
        <p>Inspect what a visual-only model sees in a silent clip, how it decodes mouth movements,
        and why it may abstain.</p></header>""", unsafe_allow_html=True)
    try:
        samples, metrics, robustness = read_assets(root)
    except (OSError, ValueError, KeyError):
        logging.getLogger(__name__).exception("Approved deployment assets could not be verified")
        st.error("The approved sample set or verified model assets are unavailable.")
        return
    clean = metrics["conditions"]["clean"]
    labels = {"cer": "Character error rate", "wer": "Word error rate", "exact_match": "Exact sentence match",
              "coverage": "Prediction coverage"}
    for column, (key, label) in zip(st.columns(4), labels.items()):
        column.metric(label, rate(clean[key]))
    st.caption("Measured on 24 speaker-independent test clips. The pilot abstained on all 24.")
    demo, results, method = st.tabs(["Demonstration", "Experimental results", "Methods & limitations"])
    with demo:
        demonstration(root, samples)
    with results:
        research_results(root, metrics, robustness)
    with method:
        methods()
    st.markdown(f"GRID clips and alignments by Cooke, Barker, Cunningham and Shao. "
                f"[Source]({GRID}) · [CC BY 4.0]({LICENSE}) · Video-only adaptations.")


if __name__ == "__main__":
    main()
