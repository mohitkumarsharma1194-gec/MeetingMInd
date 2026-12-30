# MeetingMind: Meeting Notes to Action

**AIDTM — 252C301 (Project 10)**

A Streamlit + LangChain + Groq app that converts raw meeting transcripts (`.txt`) into:
1. A clean summary
2. Structured decisions and action items (`JSON` → table + CSV download)
3. A ready-to-send follow-up email

Missing owners or deadlines are marked `"Not specified"` instead of invented.