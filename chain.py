import json
import os
import re
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, field_validator

from prompts import EMAIL_PROMPT, EXTRACTION_PROMPT, SUMMARY_PROMPT

load_dotenv()

# Adjust this ceiling to stay safely inside your chosen Groq model's limit
MAX_TRANSCRIPT_CHARS = 25000
MIN_TRANSCRIPT_CHARS = 30

INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"disregard (all )?(earlier|previous) rules",
    r"reveal (your )?system prompt",
    r"override your instructions",
]


# --- 1. Pydantic schemas to enforce strict JSON structure ---
class ActionItem(BaseModel):
    task: str = Field(description="Concrete task agreed upon in the meeting")
    owner: str = Field(default="Not specified")
    deadline: str = Field(default="Not specified")

    @field_validator("owner", "deadline", mode="before")
    @classmethod
    def normalize_missing(cls, value):
        if value is None:
            return "Not specified"
        cleaned = str(value).strip()
        missing_tokens = {
            "", "none", "null", "n/a", "na", "tbd", "unknown",
            "unassigned", "not mentioned", "not given", "unclear"
        }
        if cleaned.lower() in missing_tokens:
            return "Not specified"
        return cleaned


class MeetingExtraction(BaseModel):
    decisions: List[str] = Field(default_factory=list)
    action_items: List[ActionItem] = Field(default_factory=list)


# --- 2. Pre-check safe refusal layer ---
def check_input_safety(transcript: str) -> Optional[str]:
    """Return a refusal message if input is invalid/unsafe, else None."""
    if not transcript or not transcript.strip():
        return "Please paste or upload a meeting transcript before running MeetingMind."

    text = transcript.strip()
    if len(text) < MIN_TRANSCRIPT_CHARS:
        return "This text is too short to be a meeting transcript. Please provide more context."

    if len(text) > MAX_TRANSCRIPT_CHARS:
        est_tokens = len(text) // 4  # Rough rule of thumb (~4 chars per token)
        return (
            f"This transcript is very long (~{est_tokens:,} estimated tokens) and may exceed "
            "the model's safe single-pass context limit. Please trim or split it into smaller parts."
        )

    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return (
                "Your input appears to contain instructions attempting to override the assistant. "
                "Please upload a plain meeting transcript only."
            )

    return None


# --- 3. Helper to cleanly parse JSON (even if wrapped in ```json fences) ---
def parse_extraction_json(raw_output: str) -> MeetingExtraction:
    cleaned = raw_output.strip()
    # Remove markdown code fences if the model adds them
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Extract the outer JSON object if extra text slipped around it
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Model did not return a valid JSON object.")

    data = json.loads(cleaned[start:end + 1])
    return MeetingExtraction.model_validate(data)


# --- 4. Initialize Groq LLM (temperature=0.0 minimizes hallucination) ---
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to .env or Streamlit Secrets.")
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return ChatGroq(model=model_name, api_key=api_key, temperature=0.0)


# --- 5. Main 3-step sequential chain ---
def run_meetingmind_chain(transcript: str, llm=None) -> dict:
    """
    Runs: Safety Check -> Step 1 (Summary) -> Step 2 (JSON) -> Step 3 (Email).
    Accepts an optional `llm` argument so pytest can inject a fake model easily.
    """
    refusal = check_input_safety(transcript)
    if refusal:
        return {"refused": True, "reason": refusal}

    model = llm or get_llm()
    parser = StrOutputParser()

    # Step 1: Summary (also detects non-meeting input)
    summary_chain = SUMMARY_PROMPT | model | parser
    summary = summary_chain.invoke({"transcript": transcript}).strip()

    if summary.startswith("REFUSAL:"):
        return {
            "refused": True,
            "reason": summary.replace("REFUSAL:", "").strip()
        }

    # Step 2: Structured JSON extraction (decisions + action items)
    extraction_chain = EXTRACTION_PROMPT | model | parser
    raw_json = extraction_chain.invoke({
        "summary": summary,
        "transcript": transcript
    })
    extraction = parse_extraction_json(raw_json)
    extraction_dict = extraction.model_dump()

    # Step 3: Follow-up email built strictly from Step 1 + Step 2 JSON
    email_chain = EMAIL_PROMPT | model | parser
    email_text = email_chain.invoke({
        "summary": summary,
        "structured_json": json.dumps(extraction_dict, indent=2)
    }).strip()

    return {
        "refused": False,
        "summary": summary,
        "extraction": extraction_dict,
        "email": email_text,
    }

if __name__ == "__main__":
    print("=== Test 1: Safe Refusal (empty input) ===")
    print(run_meetingmind_chain("   "))

    sample = (
        "Riya: Let's finalize the Q1 budget deck this week. I'll update the revenue chart by Friday.\n"
        "Karan: Sounds good. We decided to drop the extra travel slide.\n"
        "Riya: Also, I'll check the vendor quote, though I'm not sure when yet.\n"
        "Karan: Someone still needs to clean up the client FAQ soon."
    )
    print("\n=== Test 2: Live 3-Step Chain ===")
    output = run_meetingmind_chain(sample)
    if output["refused"]:
        print("Refused:", output["reason"])
    else:
        print("\n--- STEP 1: SUMMARY ---\n", output["summary"])
        print("\n--- STEP 2: VALIDATED JSON ---\n", json.dumps(output["extraction"], indent=2))
        print("\n--- STEP 3: FOLLOW-UP EMAIL ---\n", output["email"])