import pandas as pd
import streamlit as st

from chain import run_meetingmind_chain

# Configure browser tab title, icon, and wide page layout
st.set_page_config(page_title="MeetingMind", page_icon="📝", layout="wide")

st.title("MeetingMind: Meeting Notes to Action")
st.caption(
    "Paste or upload a .txt meeting transcript to generate a clean summary, "
    "action items table, CSV export, and ready-to-send follow-up email."
)

# Let users either paste text directly or upload a .txt transcript
input_mode = st.radio(
    "Choose input method:",
    ["Paste transcript", "Upload .txt file"],
    horizontal=True,
)

transcript_text = ""
if input_mode == "Paste transcript":
    transcript_text = st.text_area(
        "Meeting Transcript",
        height=240,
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
        # Read uploaded bytes as UTF-8 text; replace any stray invalid characters
        transcript_text = uploaded.read().decode("utf-8", errors="replace")
        with st.expander("Preview uploaded transcript"):
            st.text(transcript_text)

# Run the 3-step chain only when the button is clicked
if st.button("Analyze Meeting", type="primary"):
    with st.spinner("Running 3-step chain (Summary → JSON → Follow-up Email)..."):
        try:
            # Save result in session_state so downloading CSV does not clear the page
            st.session_state["result"] = run_meetingmind_chain(transcript_text)
        except Exception as exc:
            st.session_state["result"] = None
            st.error(f"Could not process transcript: {exc}")

# Render saved results if available
result = st.session_state.get("result")
if result:
    if result["refused"]:
        st.warning(f"Safe Refusal: {result['reason']}")
    else:
        extraction = result["extraction"]
        decisions = extraction.get("decisions", [])
        action_items = extraction.get("action_items", [])

        # Chain Step 1
        st.subheader("1. Clean Summary")
        st.markdown(result["summary"])

        # Chain Step 2
        st.subheader("2. Decisions & Action Items")
        if decisions:
            st.markdown("**Key Decisions**")
            for decision in decisions:
                st.markdown(f"- {decision}")
        else:
            st.info("No explicit decisions were found.")

        st.markdown("**Action Items Table**")
        df = pd.DataFrame(action_items, columns=["task", "owner", "deadline"])
        if df.empty:
            st.info("No explicit action items were found.")
        else:
            df_display = df.rename(
                columns={"task": "Task", "owner": "Owner", "deadline": "Deadline"}
            )
            st.dataframe(df_display, hide_index=True)

            # Bonus Credit: Download action items as CSV
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Action Items as CSV",
                data=csv_bytes,
                file_name="meeting_action_items.csv",
                mime="text/csv",
            )

        # Helpful during viva to show exact JSON passed from Step 2 to Step 3
        with st.expander("View Raw JSON Passed from Step 2 → Step 3"):
            st.json(extraction)

        # Chain Step 3
        st.subheader("3. Ready-to-Send Follow-up Email")
        st.text_area("Copy and send:", value=result["email"], height=260)