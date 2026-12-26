"""Streamlit UI for the AI Meeting Assistant."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.analyzer import analyze_transcript
from src.audio import save_uploaded_audio
from src.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_WHISPER_MODEL,
    GEMINI_MODELS,
    SUPPORTED_AUDIO_EXTENSIONS,
    WHISPER_MODELS,
)
from src.exporter import export_to_pdf, export_to_txt
from src.rag import create_meeting_rag_chain
from src.transcriber import transcribe_audio

load_dotenv()

st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
)


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults = {
        "meeting_title": None,
        "transcription": None,
        "analysis": None,
        "rag_chain": None,
        "chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

# --- Sidebar ---
with st.sidebar:
    st.header("Configuration")

    env_api_key = os.getenv("GOOGLE_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=env_api_key,
        type="password",
        help="Free API key from Google AI Studio (aistudio.google.com/apikey).",
    )

    gemini_model = st.selectbox(
        "Gemini Model",
        options=GEMINI_MODELS,
        index=GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL),
    )

    whisper_model = st.selectbox(
        "Local Whisper Model",
        options=WHISPER_MODELS,
        index=WHISPER_MODELS.index(DEFAULT_WHISPER_MODEL),
        help="Larger models are more accurate but slower on CPU.",
    )

    translate_hindi = st.checkbox(
        "Translate Hindi to English",
        value=True,
        help="Automatically translates Hindi speech to English using Whisper.",
    )

    st.divider()
    st.caption(
        "Stack: Whisper (local) • LangChain LCEL • Gemini • ChromaDB • HuggingFace"
    )

# --- Main Header ---
st.title("🎙️ AI Meeting Assistant")
st.markdown(
    "Transcribe meetings from **audio/video files**, translate Hindi to English, "
    "extract summaries, action items & key decisions with **Gemini**, and chat with your transcript."
)

# --- Input Section ---
uploaded_file = st.file_uploader(
    "Upload audio or video file",
    type=SUPPORTED_AUDIO_EXTENSIONS,
)
process_upload = st.button("Process Uploaded File", type="primary", use_container_width=True)


def run_pipeline(audio_path: Path, title: str) -> None:
    """Execute transcription, Gemini LCEL analysis, and ChromaDB RAG indexing."""
    with st.status(f"Processing '{title}'...", expanded=True) as status:
        st.write(f"1/3 Transcribing locally with Whisper (`{whisper_model}`)...")
        transcription = transcribe_audio(
            audio_path=audio_path,
            model_size=whisper_model,
            translate_hindi=translate_hindi,
        )

        st.write(f"2/3 Summarizing & extracting insights with Gemini (`{gemini_model}`)...")
        analysis = analyze_transcript(
            transcript=transcription.text,
            api_key=api_key,
            model=gemini_model,
        )

        st.write("3/3 Indexing transcript into ChromaDB with HuggingFace embeddings...")
        rag_chain = create_meeting_rag_chain(
            transcript=transcription.text,
            api_key=api_key,
            model=gemini_model,
        )

        st.session_state.meeting_title = title
        st.session_state.transcription = transcription
        st.session_state.analysis = analysis
        st.session_state.rag_chain = rag_chain
        st.session_state.chat_history = []

        status.update(label=f"Completed '{title}'!", state="complete", expanded=False)


if process_upload:
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
    elif uploaded_file is None:
        st.error("Please upload an audio or video file first.")
    else:
        try:
            audio_path, title = save_uploaded_audio(uploaded_file)
            run_pipeline(audio_path, title)
        except Exception as exc:
            st.error(f"Failed to process uploaded file: {exc}")


# --- Results Section ---
if st.session_state.analysis and st.session_state.transcription:
    transcription = st.session_state.transcription
    analysis = st.session_state.analysis
    title = st.session_state.meeting_title or "Meeting"

    st.divider()
    st.subheader(f"Results: {title}")

    col1, col2 = st.columns(2)
    col1.metric("Detected Language", transcription.detected_language.upper())
    col2.metric(
        "Hindi → English Translation",
        "Applied" if transcription.translated_to_english else "Not Needed",
    )

    tab_summary, tab_transcript, tab_chat, tab_export = st.tabs(
        ["📋 Summary & Insights", "📝 Transcript", "💬 Chat with Meeting", "⬇️ Export"]
    )

    with tab_summary:
        st.markdown("### Executive Summary")
        st.write(analysis.summary)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### ✅ Action Items")
            if analysis.action_items:
                for item in analysis.action_items:
                    st.markdown(f"- {item}")
            else:
                st.info("No action items identified.")

        with c2:
            st.markdown("### 🎯 Key Decisions")
            if analysis.key_decisions:
                for decision in analysis.key_decisions:
                    st.markdown(f"- {decision}")
            else:
                st.info("No key decisions identified.")

    with tab_transcript:
        st.text_area(
            "Meeting Transcript",
            value=transcription.text,
            height=400,
            label_visibility="collapsed",
        )

    with tab_chat:
        st.markdown("Ask questions about the meeting transcript (powered by ChromaDB + Gemini).")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask a question about this meeting..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching transcript..."):
                    try:
                        answer = st.session_state.rag_chain.invoke(prompt)
                    except Exception as exc:
                        answer = f"Error querying transcript: {exc}"
                st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    with tab_export:
        st.markdown("### Download Meeting Report")
        safe_filename = "".join(c if c.isalnum() or c in "-_" else "_" for c in title).strip("_") or "meeting"

        txt_data = export_to_txt(
            title=title,
            detected_language=transcription.detected_language,
            translated_to_english=transcription.translated_to_english,
            analysis=analysis,
            transcript=transcription.text,
        )
        pdf_data = export_to_pdf(
            title=title,
            detected_language=transcription.detected_language,
            translated_to_english=transcription.translated_to_english,
            analysis=analysis,
            transcript=transcription.text,
        )

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="📄 Download TXT",
                data=txt_data,
                file_name=f"{safe_filename}_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="📕 Download PDF",
                data=pdf_data,
                file_name=f"{safe_filename}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
