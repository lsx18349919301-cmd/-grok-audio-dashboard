"""
Grok AI Tutor — Audio Annotation Dashboard
Human-in-the-loop audio transcription & quality assessment tool.
"""
import os

# Ensure ffmpeg is on PATH (for Whisper audio loading)
_ffmpeg_dir = r"C:\Users\Isco Li\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin"
if os.path.isdir(_ffmpeg_dir):
    os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

import streamlit as st
import json
import time
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import librosa
import librosa.display
from pathlib import Path
from datetime import datetime
from utils.features import get_waveform, get_mel_spectrogram
from utils.whisper_utils import transcribe
from utils.classifier import predict as ml_predict

st.set_page_config(page_title="Audio Annotation Dashboard", page_icon="🎙️", layout="wide")

# ============================================================
# Config
# ============================================================
ANNOTATIONS_DIR = Path(__file__).parent / "annotations"
ANNOTATIONS_DIR.mkdir(exist_ok=True)

QUICK_TAGS = ["[咳嗽]", "[呃/啊]", "[听不清]", "[四川方言]", "[重复]", "[语速过快]", "[沉默]", "[笑声]"]
DIALECTS = ["标准普通话", "西南官话-四川", "粤语", "吴语", "闽南语", "其他方言", "非中文"]
AUDIO_QUALITIES = ["Clean", "Slightly Noisy", "Noisy", "Very Noisy"]

st.markdown("""
<style>
.stApp { background: #0f1117; }
h1, h2, h3, h4 { color: #e8eaed; }
p, li, label, div { color: #bdc1c6; }
.stButton button {
    background: #1a73e8; color: white; border: none; border-radius: 8px;
    padding: 6px 16px; font-size: 13px; transition: all 0.2s;
}
.stButton button:hover { background: #1557b0; transform: scale(1.03); }
.tag-btn button {
    background: #303134; color: #8ab4f8; border: 1px solid #5f6368;
    border-radius: 20px; padding: 4px 14px; font-size: 12px;
}
.tag-btn button:hover { background: #3c4043; border-color: #8ab4f8; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Session State
# ============================================================
if "transcription" not in st.session_state:
    st.session_state.transcription = None
if "edited_text" not in st.session_state:
    st.session_state.edited_text = ""
if "annotations" not in st.session_state:
    st.session_state.annotations = []
if "current_audio" not in st.session_state:
    st.session_state.current_audio = None
if "dialect" not in st.session_state:
    st.session_state.dialect = "标准普通话"
if "quality" not in st.session_state:
    st.session_state.quality = "Clean"
if "ml_result" not in st.session_state:
    st.session_state.ml_result = None

# ============================================================
# Sidebar: Queue + History
# ============================================================
with st.sidebar:
    st.markdown("### 🎙️ Audio Annotation")
    st.markdown("*Grok AI Tutor — Human-in-the-Loop*")

    st.divider()

    # Upload
    uploaded = st.file_uploader("Upload Audio", type=["wav", "mp3", "m4a", "ogg"], key="uploader")

    # Transcribe button
    if uploaded and st.button("🔍 Transcribe & Analyze", use_container_width=True):
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        st.session_state.current_audio = tmp_path

        with st.spinner("Whisper transcribing + ML analysis..."):
            result = transcribe(tmp_path)
            st.session_state.transcription = result
            st.session_state.edited_text = result["text"]
            st.session_state.ml_result = ml_predict(tmp_path)
        st.success(f"Done! Language: {result['language']} | Quality: {st.session_state.ml_result.get('label', 'N/A')}")
        st.rerun()

    st.divider()

    # ML Prediction
    if st.session_state.ml_result:
        ml = st.session_state.ml_result
        st.markdown("#### 🤖 ML Prediction")
        label_color = "#34a853" if ml.get("label") == "Standard" else "#fbbc04" if ml.get("label") == "Dialect" else "#ea4335"
        st.markdown(f"""
        <div style="background:#1e1e2e;border:1px solid {label_color};border-radius:12px;padding:12px">
            <div style="font-size:16px;font-weight:600;color:{label_color}">{ml.get('label', 'N/A')}</div>
            <div style="font-size:12px;color:#9aa0a6;margin-top:4px">Confidence: {ml.get('confidence', 0):.0%}</div>
        </div>
        """, unsafe_allow_html=True)

        # Show probabilities
        probs = ml.get("probabilities", {})
        if probs:
            for lbl, prob in probs.items():
                color = "#34a853" if lbl == ml.get("label") else "#5f6368"
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:8px;margin:4px 0">
                    <span style="width:70px;font-size:11px;color:#9aa0a6">{lbl}</span>
                    <div style="flex:1;height:6px;background:#303134;border-radius:3px">
                        <div style="width:{prob*100}%;height:6px;background:{color};border-radius:3px"></div>
                    </div>
                    <span style="width:35px;font-size:10px;color:#9aa0a6;text-align:right">{prob:.0%}</span>
                </div>
                """, unsafe_allow_html=True)

    st.divider()

    # Annotation history
    st.markdown("#### 📋 History")
    saved = sorted(ANNOTATIONS_DIR.glob("*.json"), key=os.path.getmtime, reverse=True)[:10]
    for f in saved:
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        st.markdown(f"`{data.get('audio_file', '?')}` — {data.get('timestamp', '')[:16]}")
        st.caption(f"Dialect: {data.get('dialect', '?')} | Quality: {data.get('audio_quality', '?')}")

# ============================================================
# Main Content
# ============================================================
st.markdown("# 🎙️ Audio QA & Annotation Dashboard")
st.caption("AI-powered transcription + Human-in-the-loop correction for RLHF data collection")

if not st.session_state.transcription:
    st.info("👆 Upload an audio file and click **Transcribe & Analyze** to begin.")
    st.stop()

trans = st.session_state.transcription

# Layout: 3 columns
col1, col2, col3 = st.columns([3, 4, 3])

# ============================================================
# Col 1: Player + Waveform + Spectrogram
# ============================================================
with col1:
    st.markdown("### 🔊 Audio Player")
    if st.session_state.current_audio:
        st.audio(st.session_state.current_audio)

    st.divider()

    st.markdown("### 📈 Waveform")
    if st.session_state.current_audio:
        y, sr, time_arr = get_waveform(st.session_state.current_audio)
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.plot(time_arr, y, color="#8ab4f8", linewidth=0.6)
        ax.set_facecolor("#1e1e2e")
        fig.patch.set_facecolor("#0f1117")
        for seg in trans["segments"]:
            if seg["confidence"] < 0.7:
                ax.axvspan(seg["start"], seg["end"], alpha=0.15, color="red")
        ax.set_xlabel("Time (s)", color="#bdc1c6")
        ax.set_ylabel("Amplitude", color="#bdc1c6")
        ax.tick_params(colors="#bdc1c6")
        st.pyplot(fig)
        st.caption("🔴 Red zones = low Whisper confidence (< 0.7)")

    st.divider()

    st.markdown("### 🌈 Mel Spectrogram")
    if st.session_state.current_audio:
        mel_db, sr2 = get_mel_spectrogram(st.session_state.current_audio)
        fig2, ax2 = plt.subplots(figsize=(5, 2.5))
        img = librosa.display.specshow(mel_db, sr=sr2, x_axis="time", y_axis="mel",
                                        ax=ax2, cmap="magma")
        ax2.set_facecolor("#1e1e2e")
        fig2.patch.set_facecolor("#0f1117")
        ax2.tick_params(colors="#bdc1c6")
        st.pyplot(fig2)

# ============================================================
# Col 2: AI Transcription + Word-level Highlighting
# ============================================================
with col2:
    st.markdown("### 🤖 AI Transcription")
    lang = trans.get("language", "?")
    avg_conf = trans.get("avg_confidence", 0)
    conf_color = "#34a853" if avg_conf > 0.8 else "#fbbc04" if avg_conf > 0.6 else "#ea4335"
    st.markdown(f"""
        <span style="background:#1a73e8;color:white;padding:2px 10px;border-radius:12px;font-size:12px;margin-right:8px">{lang.upper()}</span>
        <span style="background:{conf_color};color:white;padding:2px 10px;border-radius:12px;font-size:12px">Confidence: {avg_conf:.0%}</span>
    """, unsafe_allow_html=True)
    st.caption("🔴 Red = AI uncertain. Focus your correction here.")
    st.divider()

    # Word-level display with low-confidence words highlighted in red
    for seg in trans["segments"]:
        conf = seg["confidence"]
        bg = "rgba(234,67,53,0.1)" if conf < 0.6 else "rgba(251,188,4,0.05)" if conf < 0.8 else "transparent"
        border = "#ea4335" if conf < 0.6 else "#fbbc04" if conf < 0.8 else "#5f6368"

        # Build highlighted text with individual word spans
        words_html = ""
        for w in seg.get("words", []):
            w_conf = w.get("confidence", 0)
            if w_conf < 0.5:
                words_html += f'<span style="background:#ea4335;color:white;padding:1px 3px;border-radius:3px" title="conf: {w_conf:.0%}">{w["word"]}</span> '
            elif w_conf < 0.7:
                words_html += f'<span style="background:rgba(251,188,4,0.4);padding:1px 3px;border-radius:3px" title="conf: {w_conf:.0%}">{w["word"]}</span> '
            else:
                words_html += f'<span>{w["word"]}</span> '

        st.markdown(f"""
        <div style="background:{bg};border-left:3px solid {border};padding:8px 12px;margin:4px 0;border-radius:4px">
            <span style="color:#9aa0a6;font-size:10px">{seg['start']:.1f}s - {seg['end']:.1f}s</span>
            <span style="color:#9aa0a6;font-size:10px;margin-left:8px">conf: {conf:.0%}</span>
            <br><span style="color:#e8eaed;font-size:14px;line-height:1.8">{words_html}</span>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# Col 3: Human Correction Panel
# ============================================================
with col3:
    st.markdown("### ✏️ Human Correction")

    # Step indicator
    st.markdown("""
    <div style="background:#1a73e8;color:white;padding:8px 14px;border-radius:10px;font-size:13px;margin-bottom:12px">
        <strong>How to correct:</strong> 1) Listen to audio 2) Fix red/yellow words below 3) Add tags 4) Save
    </div>
    """, unsafe_allow_html=True)

    # Audio quality + Dialect in one row
    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
        st.session_state.dialect = st.selectbox("Dialect", DIALECTS,
            index=DIALECTS.index(st.session_state.dialect) if st.session_state.dialect in DIALECTS else 0,
            key="dialect_select")
    with meta_col2:
        st.session_state.quality = st.selectbox("Quality", AUDIO_QUALITIES,
            index=AUDIO_QUALITIES.index(st.session_state.quality) if st.session_state.quality in AUDIO_QUALITIES else 0,
            key="quality_select")

    st.divider()

    # Quick Tags
    st.markdown("**🔖 Quick Tags** — Click to insert at cursor position")
    st.markdown("""
    <style>
    .st-key-tag_btn_cough button, .st-key-tag_btn_uh button, .st-key-tag_btn_unclear button,
    .st-key-tag_btn_dialect button, .st-key-tag_btn_repeat button, .st-key-tag_btn_fast button,
    .st-key-tag_btn_silence button, .st-key-tag_btn_laugh button {
        font-size: 11px !important; padding: 4px 8px !important; border-radius: 14px !important;
        background: #303134 !important; color: #8ab4f8 !important; border: 1px solid #5f6368 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    tag_cols = st.columns(4)
    for i, tag in enumerate(QUICK_TAGS):
        with tag_cols[i % 4]:
            if st.button(tag, key=f"tag_btn_{i}", use_container_width=True):
                st.session_state.edited_text = st.session_state.edited_text + " " + tag
                st.rerun()

    st.divider()

    # Original AI text (read-only, for reference)
    st.markdown("**📝 AI Output** (read-only reference)")
    st.markdown(f"""
    <div style="background:#1e1e2e;border:1px solid #303134;padding:10px;border-radius:8px;color:#9aa0a6;font-size:13px;max-height:100px;overflow-y:auto">
        {trans['text']}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**👇 Your Correction** (edit below)")
    st.text_area(
        "Correct the transcription",
        height=350,
        key="edited_text",
        label_visibility="collapsed",
        placeholder="Edit the AI transcription here...",
    )

    # Show diff stats
    if st.session_state.edited_text != trans["text"]:
        ai_words = trans["text"].split()
        human_words = st.session_state.edited_text.split()
        added = len([w for w in human_words if w not in ai_words])
        removed = len([w for w in ai_words if w not in human_words])
        st.caption(f"🟢 {added} words added &nbsp;|&nbsp; 🔴 {removed} words removed")

    st.divider()

    # Save / Reset
    save_col1, save_col2 = st.columns(2)
    with save_col1:
        if st.button("💾 Save Annotation", use_container_width=True):
            annotation = {
                "audio_file": Path(st.session_state.current_audio).name if st.session_state.current_audio else "unknown",
                "ai_transcription": trans["text"],
                "human_correction": st.session_state.edited_text,
                "ai_language": trans.get("language", "unknown"),
                "ai_avg_confidence": trans["avg_confidence"],
                "audio_quality": st.session_state.quality,
                "dialect": st.session_state.dialect,
                "timestamp": datetime.now().isoformat(),
                "segments": trans["segments"],
            }
            fname = f"annotation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            fpath = ANNOTATIONS_DIR / fname
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(annotation, f, ensure_ascii=False, indent=2)
            st.success(f"Saved to {fname}")
            st.balloons()

    with save_col2:
        if st.button("🔄 New File", use_container_width=True):
            st.session_state.transcription = None
            st.session_state.edited_text = ""
            st.session_state.current_audio = None
            st.session_state.ml_result = None
            st.rerun()
