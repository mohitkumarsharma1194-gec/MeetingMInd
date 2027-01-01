import os

import pandas as pd
import streamlit as st

import chain

MAX_CHARS = getattr(chain, "MAX_TRANSCRIPT_CHARS", 25000)
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SAMPLE_TRANSCRIPTS = {
    "Clean Sync": (
        "Aarav: Quick sprint sync for the campus analytics portal. "
        "We decided to move the demo day to March 14.\n"
        "Meera: Sounds good. I will finish the login validation fix by Wednesday.\n"
        "Aarav: Great. I will share the updated slide deck with the faculty reviewer "
        "by Thursday evening.\n"
        "Dev: I will prepare the sample CSV export guide by Friday at 11 AM."
    ),
    "Missing Details": (
        "Riya: Let's finalize the Q1 budget deck this week. "
        "We decided to drop the extra travel slide.\n"
        "Karan: I will update the revenue chart by Friday.\n"
        "Riya: I'll also check the vendor quote, though I'm not sure when yet.\n"
        "Karan: Someone still needs to clean up the client FAQ soon.\n"
        "Aarav: And we should schedule a dry-run presentation by Monday morning."
    ),
    "Not a Meeting": (
        "Quick Masala Chai Recipe:\n"
        "Boil 1 cup of water with crushed ginger, two green cardamoms, "
        "and one teaspoon of black tea leaves.\n"
        "Add half a cup of milk and sugar to taste, simmer for three minutes, "
        "strain into a cup, and serve hot."
    ),
}

st.set_page_config(
    page_title="MeetingMind",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle visual polish: spacing, gradient header, softer corners
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        .mm-hero {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            border: 1px solid rgba(99, 102, 241, 0.28);
            background: linear-gradient(
                135deg,
                rgba(99, 102, 241, 0.16) 0%,
                rgba(15, 23, 42, 0.65) 60%,
                rgba(30, 41, 59, 0.9) 100%
            );
            margin-bottom: 1.25rem;
        }
        .mm-title {
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            background: linear-gradient(90deg, #E2E8F0 0%, #A5B4FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .mm-subtitle {
            color: #CBD5E1;
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
        }
        .mm-pill {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #C7D2FE;
            border: 1px solid rgba(129, 140, 248, 0.45);
            background: rgba(99, 102, 241, 0.18);
            margin-bottom: 0.5rem;
        }
        .stTextArea textarea {
            border-radius: 10px;
        }
        div.stButton > button {
            border-radius: 10px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state keys once
st.session_state.setdefault("input_mode", "Paste transcript")
st.session_state.setdefault("transcript_input", "")
st.session_state.setdefault("result", None)
st.session_state.setdefault("actions_base", None)
st.session_state.setdefault("edited_actions", None)
st.session_state.setdefault("missing_only", False)


def load_sample(sample_text: str) -> None:
    st.session_state["input_mode"] = "Paste transcript"
    st.session_state["transcript_input"] = sample_text
    st.session_state["result"] = None
    st.session_state["actions_base"] = None
    st.session_state["edited_actions"] = None
    st.session_state.pop("actions_editor", None)
    st.session_state["missing_only"] = False


def clear_workspace() -> None:
    st.session_state["transcript_input"] = ""
    st.session_state["result"] = None
    st.session_state["actions_base"] = None
    st.session_state["edited_actions"] = None
    st.session_state.pop("actions_editor", None)
    st.session_state["missing_only"] = False


def normalize_actions_df(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for col in ("task", "owner", "deadline"):
        if col not in normalized.columns:
            normalized[col] = ""
    normalized = normalized[["task", "owner", "deadline"]]
    normalized["task"] = normalized["task"].fillna("").astype(str).str.strip()
    for col in ("owner", "deadline"):
        cleaned = normalized[col].fillna("").astype(str).str.strip()
        normalized[col] = cleaned.mask(cleaned.eq(""), "Not specified")
    return normalized


def build_markdown_report(
    summary: str,
    decisions: list,
    actions_df: pd.DataFrame,
    email: str,
) -> str:
    lines = [
        "# MeetingMind Report",
        "",
        "## 1. Clean Summary",
        summary,
        "",
        "## 2. Key Decisions",
    ]
    if decisions:
        lines.extend(f"- {decision}" for decision in decisions)
    else:
        lines.append("_No explicit decisions were recorded._")

    lines.extend(["", "## 3. Action Items"])
    if actions_df.empty:
        lines.append("_No explicit action items were found._")
    else:
        lines.append("| Task | Owner | Deadline |")
        lines.append("| :--- | :--- | :--- |")
        for _, row in actions_df.iterrows():
            task = str(row["task"]).replace("|", "\\|")
            owner = str(row["owner"]).replace("|", "\\|")
            deadline = str(row["deadline"]).replace("|", "\\|")
            lines.append(f"| {task} | {owner} | {deadline} |")

    lines.extend(["", "## 4. Follow-up Email", email])
    return "\n".join(lines)


# --- Sidebar: Quick demos & pipeline context ---
with st.sidebar:
    st.markdown("### MeetingMind")
    st.caption("AIDTM 252C301 · Project 10 · 3-Step Pipeline")
    st.markdown("---")

    st.markdown("**Quick Demo Transcripts**")
    st.caption("Load a ready transcript straight into the editor.")
    for label, text in SAMPLE_TRANSCRIPTS.items():
        st.button(
            f"Load: {label}",
            on_click=load_sample,
            args=(text,),
            key=f"sample_{label}",
        )

    st.markdown("---")
    st.markdown("**How the Chain Works**")
    st.markdown(
        "1. **Summary** — Checks meeting validity & distills key points\n"
        "2. **JSON Extraction** — Strict schema; missing details → `Not specified`\n"
        "3. **Follow-up Email** — Grounded strictly in Steps 1 & 2"
    )

    st.markdown("---")
    st.caption(f"Model: `{MODEL_NAME}`")
    st.caption(f"Limit: `{MAX_CHARS:,}` chars (~`{MAX_CHARS // 4:,}` est. tokens)")

# --- Main Hero Header ---
st.markdown(
    """
    <div class="mm-hero">
        <div class="mm-pill">3-Step LangChain + Groq Pipeline</div>
        <h1 class="mm-title">MeetingMind: Meeting Notes to Action</h1>
        <p class="mm-subtitle">
            Turn raw meeting transcripts into a factual summary, validated action items,
            editable CSV export, and a ready-to-send follow-up email.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Input Card ---
with st.container(border=True):
    st.radio(
        "Choose input method:",
        ["Paste transcript", "Upload .txt file"],
        horizontal=True,
        key="input_mode",
    )

    transcript_text = ""
    if st.session_state["input_mode"] == "Paste transcript":
        transcript_text = st.text_area(
            "Meeting Transcript",
            height=220,
            key="transcript_input",
            placeholder=(
                "Example:\n"
                "Riya: Let's finalize the Q1 slide deck by Friday.\n"
                "Karan: I'll handle the budget chart.\n"
                "Riya: Someone also needs to review the client FAQ."
            ),
        )
    else:
        uploaded = st.file_uploader("Upload a meeting transcript (.txt)", type=["txt"])
        if uploaded is not None:
            transcript_text = uploaded.read().decode("utf-8", errors="replace")
            with st.expander("Preview uploaded transcript"):
                st.text(transcript_text)

    # Size & estimated token meter (updates on Ctrl+Enter or leaving the text box)
    char_count = len(transcript_text.strip())
    est_tokens = char_count // 4
    st.progress(min(char_count / MAX_CHARS, 1.0))
    counter_text = f"{char_count:,} / {MAX_CHARS:,} chars (~{est_tokens:,} est. tokens)"
    if char_count > MAX_CHARS:
        st.caption(f":red[{counter_text} — exceeds single-pass limit]")
    else:
        st.caption(counter_text)

    btn_col1, btn_col2, _ = st.columns([1.4, 1.1, 4.5])
    with btn_col1:
        analyze_clicked = st.button("Analyze Meeting", type="primary")
    with btn_col2:
        st.button("Clear Workspace", on_click=clear_workspace)

if analyze_clicked:
    with st.status("Running 3-step chain (Summary → JSON → Follow-up Email)...", expanded=True) as status:
        try:
            st.write("Checking input safety and executing Groq pipeline...")
            output = chain.run_meetingmind_chain(transcript_text)
            st.session_state["result"] = output
            st.session_state.pop("actions_editor", None)
            st.session_state["missing_only"] = False

            if output["refused"]:
                st.session_state["actions_base"] = None
                st.session_state["edited_actions"] = None
                status.update(label="Input refused by safety guard", state="complete", expanded=False)
            else:
                items = output["extraction"].get("action_items", [])
                base_df = normalize_actions_df(
                    pd.DataFrame(items, columns=["task", "owner", "deadline"])
                )
                st.session_state["actions_base"] = base_df.copy()
                st.session_state["edited_actions"] = base_df.copy()
                status.update(label="Analysis complete", state="complete", expanded=False)
                st.toast("Summary, action items, and follow-up email are ready!")
        except Exception as exc:
            st.session_state["result"] = None
            st.session_state["actions_base"] = None
            st.session_state["edited_actions"] = None
            status.update(label="Processing failed", state="error", expanded=True)
            st.error(f"Could not process transcript: {exc}")

# --- Results Area ---
result = st.session_state.get("result")
if result:
    if result["refused"]:
        st.warning(f"**Safe Refusal:** {result['reason']}")
    else:
        extraction = result["extraction"]
        decisions = extraction.get("decisions", [])
        raw_items = extraction.get("action_items", [])

        if st.session_state["edited_actions"] is None:
            base_df = normalize_actions_df(
                pd.DataFrame(raw_items, columns=["task", "owner", "deadline"])
            )
            st.session_state["actions_base"] = base_df.copy()
            st.session_state["edited_actions"] = base_df.copy()

        actions_df = st.session_state["edited_actions"]
        tab_summary, tab_actions, tab_email, tab_json = st.tabs(
            ["Summary", "Decisions & Actions", "Follow-up Email", "Raw JSON"]
        )

        # Tab 1: Clean Summary
        with tab_summary:
            with st.container(border=True):
                st.markdown(result["summary"])

        # Tab 2: Decisions, Editable Action Table & CSV Export
        with tab_actions:
            with st.container(border=True):
                st.markdown("**Key Decisions**")
                if decisions:
                    for decision in decisions:
                        st.markdown(f"- {decision}")
                else:
                    st.info("No explicit decisions were recorded.")

            with st.container(border=True):
                head_col, toggle_col = st.columns([3, 2])
                with head_col:
                    st.markdown("**Action Items**")
                with toggle_col:
                    missing_only = st.toggle(
                        "Only missing owner/deadline",
                        key="missing_only",
                    )

                if actions_df.empty and not missing_only:
                    st.info("No explicit action items were found.")
                elif missing_only:
                    # Sync base table so toggling back to the editor preserves edits cleanly
                    st.session_state["actions_base"] = st.session_state["edited_actions"].copy()
                    missing_mask = (
                        actions_df["owner"].str.strip().str.lower().eq("not specified")
                        | actions_df["deadline"].str.strip().str.lower().eq("not specified")
                    )
                    filtered_df = actions_df[missing_mask].rename(
                        columns={"task": "Task", "owner": "Owner", "deadline": "Deadline"}
                    )
                    if filtered_df.empty:
                        st.success("Every action item has both an owner and a deadline.")
                    else:
                        st.dataframe(filtered_df, hide_index=True)
                    st.caption(
                        f"Filtered view is read-only. CSV export still includes all "
                        f"{len(actions_df)} action item(s)."
                    )
                else:
                    if st.session_state["actions_base"] is None:
                        st.session_state["actions_base"] = st.session_state["edited_actions"].copy()
                    st.caption(
                        "Click any cell to edit typos or fill in missing owners/deadlines "
                        "before downloading CSV."
                    )
                    edited_df = st.data_editor(
                        st.session_state["actions_base"],
                        num_rows="dynamic",
                        hide_index=True,
                        column_config={
                            "task": st.column_config.TextColumn("Task", width="large", required=True),
                            "owner": st.column_config.TextColumn("Owner", width="medium"),
                            "deadline": st.column_config.TextColumn("Deadline", width="medium"),
                        },
                        key="actions_editor",
                    )
                    actions_df = normalize_actions_df(edited_df)
                    st.session_state["edited_actions"] = actions_df

                if not actions_df.empty:
                    csv_bytes = actions_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Action Items as CSV",
                        data=csv_bytes,
                        file_name="meeting_action_items.csv",
                        mime="text/csv",
                    )

        # Tab 3: Copyable Follow-up Email & Report Downloads
        with tab_email:
            with st.container(border=True):
                st.caption("Use the copy icon in the top-right corner of the box below.")
                st.code(result["email"], language=None, wrap_lines=True)

                dl_col1, dl_col2, _ = st.columns([1.4, 1.8, 3.8])
                with dl_col1:
                    st.download_button(
                        label="Download Email (.txt)",
                        data=result["email"].encode("utf-8"),
                        file_name="follow_up_email.txt",
                        mime="text/plain",
                    )
                with dl_col2:
                    report_md = build_markdown_report(
                        result["summary"],
                        decisions,
                        actions_df,
                        result["email"],
                    )
                    st.download_button(
                        label="Download Full Report (.md)",
                        data=report_md.encode("utf-8"),
                        file_name="meeting_report.md",
                        mime="text/markdown",
                    )

        # Tab 4: Original Step 2 JSON (for viva walkthrough)
        with tab_json:
            with st.container(border=True):
                st.caption(
                    "Exact Pydantic-validated JSON passed from Step 2 → Step 3 "
                    "(before any manual edits made in the Action Items table)."
                )
                st.json(extraction)