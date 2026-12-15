import os

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from pandasai import SmartDataframe
from pandasai.responses.response_parser import ResponseParser

from opencode_llm import OpenCodeZenLLM

load_dotenv()  # .env
load_dotenv(".env.local")  # legacy local overrides, if present

# Custom response parser to display outputs in Streamlit
class StreamlitResponse(ResponseParser):
    def __init__(self, context):
        super().__init__(context)  # Pass context to the parent class

    def format_dataframe(self, result):
        st.dataframe(result["value"])

    def format_plot(self, result):
        st.image(result["value"])  # Display plot image

    def format_other(self, result):
        st.write(result["value"])

def get_api_key() -> str | None:
    """Prefer the environment/.env; fall back to Streamlit secrets when deployed."""
    key = os.environ.get("OPENCODE_API_KEY")
    if key:
        return key
    try:
        return st.secrets["OPENCODE_API_KEY"]
    except Exception:
        return None


# Initialize the model (OpenCode Zen `big-pickle`, OpenAI-compatible endpoint)
model = None
try:
    model = OpenCodeZenLLM(api_key=get_api_key())
    st.success("Model loaded successfully.")
except Exception as e:
    st.error(f"Failed to load model: {e}")

st.title("Data Analysis with PandaAI")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None and model is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### Preview of Data", data.head(3))

    try:
        df = SmartDataframe(data, config={
            "llm": model,
            "response_parser": StreamlitResponse,  # Pass the class, not an instance
            "enforce_privacy": False
        })
        st.success("SmartDataframe initialized.")
    except Exception as e:
        st.error(f"Failed to initialize SmartDataframe: {e}")

    prompt = st.text_area("🔎 Enter your prompt:")

    if st.button("Generate"):
        if prompt:
            with st.spinner("Generating response..."):
                try:
                    response = df.chat(prompt)
                    if response:  # Handles non-plotted plain text or structured responses
                        st.write(response)
                except Exception as e:
                    st.error(f"Error during generation: {e}")
