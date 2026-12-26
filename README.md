# AI Meeting Assistant (Gemini Free Tier)

An AI Meeting Assistant built in Python that ingests **uploaded audio/video files**, transcribes locally with **Whisper** (translating Hindi to English when needed), extracts summaries, action items, and key decisions via **LangChain LCEL + Google Gemini**, and provides a **ChromaDB + HuggingFace** RAG chat interface inside **Streamlit** with **PDF** and **TXT** export.

## Features
- **Audio Ingestion:** Upload local audio or video files (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.ogg`, `.webm`, `.flac`).
- **Local Whisper + Hindi Translation:** Detects spoken language locally and translates Hindi speech to English (`task="translate"`).
- **LangChain LCEL + Gemini:** Uses `ChatGoogleGenerativeAI` (`gemini-2.5-flash` / `gemini-2.0-flash` / `gemini-2.5-flash-lite`) with `JsonOutputParser` to extract structured summaries, action items, and key decisions.
- **RAG Chat:** Splits transcripts, embeds with `sentence-transformers/all-MiniLM-L6-v2` (`HuggingFaceEmbeddings`), stores in `ChromaDB`, and answers questions via an LCEL RAG chain.
- **Export:** Download full meeting reports as `.txt` or `.pdf` (`fpdf2`).

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Set your free Gemini API key (get one at [Google AI Studio](https://aistudio.google.com/apikey)):
   ```powershell
   copy .env.example .env
   # Edit .env and set GOOGLE_API_KEY=...
   ```
   *(You can also paste the key directly into the Streamlit sidebar.)*

4. Run the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
