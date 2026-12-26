"""Unit tests for core AI Meeting Assistant modules."""

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.analyzer import MeetingAnalysis, build_analysis_chain
from src.exporter import export_to_pdf, export_to_txt
from src.rag import format_docs, split_transcript


def test_analysis_chain_parses_structured_output():
    payload = {
        "summary": "The team aligned on Q3 launch dates.",
        "action_items": ["Alice to finalize API docs by Friday"],
        "key_decisions": ["Launch beta on July 15"],
    }
    fake_llm = FakeListChatModel(responses=[json.dumps(payload)])
    chain = build_analysis_chain(fake_llm)

    result = chain.invoke({"transcript": "Alice will finalize API docs by Friday. We launch beta July 15."})
    analysis = MeetingAnalysis(**result)

    assert analysis.summary == payload["summary"]
    assert analysis.action_items == payload["action_items"]
    assert analysis.key_decisions == payload["key_decisions"]


def test_split_and_format_transcript():
    text = "Sentence one. " * 100
    docs = split_transcript(text, chunk_size=200, chunk_overlap=40)
    assert len(docs) > 1
    formatted = format_docs(docs[:2])
    assert "---" in formatted


def test_export_txt_and_pdf():
    analysis = MeetingAnalysis(
        summary="Discussed product roadmap — Q4 goals.",
        action_items=["Bob to send budget • today"],
        key_decisions=["Approved “Phase 2” rollout"],
    )
    txt = export_to_txt(
        title="Weekly Sync",
        detected_language="hi",
        translated_to_english=True,
        analysis=analysis,
        transcript="We approved Phase 2 rollout.",
    )
    assert "Weekly Sync" in txt
    assert "Translated to English: Yes" in txt
    assert "Approved “Phase 2” rollout" in txt

    pdf_bytes = export_to_pdf(
        title="Weekly Sync",
        detected_language="hi",
        translated_to_english=True,
        analysis=analysis,
        transcript="We approved Phase 2 rollout.",
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500
