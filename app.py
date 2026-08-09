import pandas as pd
import os
import streamlit as st
from dotenv import load_dotenv
from pandasai import SmartDataframe
from pandasai.responses.response_parser import ResponseParser

from opencode_llm import OpenCodeZenLLM

load_dotenv()  # .env
load_dotenv(".env.local")  # legacy local overrides, if present


def get_api_key() -> str | None:
    """Prefer the environment/.env; fall back to Streamlit secrets when deployed."""
    key = os.environ.get("OPENCODE_API_KEY")
    if key:
        return key
    try:
        return st.secrets["OPENCODE_API_KEY"]
    except Exception:
        return None


# Initialize the language model (OpenCode Zen `big-pickle`, OpenAI-compatible endpoint)
llm = OpenCodeZenLLM(api_key=get_api_key())

def load_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return None
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file)

class StreamlitResponse(ResponseParser):
    def format_dataframe(self, result):
        st.dataframe(result["value"])

    def format_plot(self, result):
        st.image(result["value"])

    def format_other(self, result):
        st.write(result["value"])

# Streamlit app title
st.write("# Chat with CSV / Excel Data 🦙")

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.write(df)

    # Form to capture user input and submit
    with st.form(key="query_form"):
        query = st.text_area("🗣️ Chat with Dataframe", key="query_input")
        submit_button = st.form_submit_button(label="Generate")

    # Process the query when the form is submitted
    if submit_button and query:
        with st.spinner("Generating response..."):
            query_engine = SmartDataframe(df, config={"llm": llm, "response_parser": StreamlitResponse})
            answer = query_engine.chat(query)
            st.write(answer)
