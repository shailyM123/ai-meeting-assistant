"""LangChain LCEL meeting summarization and extraction using Gemini."""

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from src.config import DEFAULT_GEMINI_MODEL


class MeetingAnalysis(BaseModel):
    """Structured meeting analysis output."""

    summary: str = Field(description="Concise executive summary of the meeting.")
    action_items: list[str] = Field(
        default_factory=list,
        description="List of concrete action items with owners/deadlines if mentioned.",
    )
    key_decisions: list[str] = Field(
        default_factory=list,
        description="List of key decisions made during the meeting.",
    )


def get_gemini_llm(api_key: str, model: str = DEFAULT_GEMINI_MODEL):
    """Instantiate a ChatGoogleGenerativeAI client for the Gemini free tier."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
    )


def build_analysis_chain(llm: Runnable) -> Runnable:
    """Build a LangChain LCEL chain that extracts summary, action items, and key decisions."""
    parser = JsonOutputParser(pydantic_object=MeetingAnalysis)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert AI Meeting Assistant. Analyze the meeting transcript "
                "and extract:\n"
                "1. A clear, concise summary.\n"
                "2. Action items (include owner and due date if mentioned).\n"
                "3. Key decisions agreed upon.\n\n"
                "If any section has no items, return an empty list for that field.\n"
                "{format_instructions}",
            ),
            ("human", "Meeting Transcript:\n\n{transcript}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    return prompt | llm | parser


def analyze_transcript(
    transcript: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> MeetingAnalysis:
    """Run the LCEL analysis chain on a transcript and return MeetingAnalysis."""
    if not transcript.strip():
        return MeetingAnalysis(
            summary="No speech was detected in the audio.",
            action_items=[],
            key_decisions=[],
        )

    llm = get_gemini_llm(api_key=api_key, model=model)
    chain = build_analysis_chain(llm)
    raw_result = chain.invoke({"transcript": transcript})
    return MeetingAnalysis(**raw_result)
