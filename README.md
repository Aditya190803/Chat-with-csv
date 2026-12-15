## Chat with CSV / Excel Data

> [!NOTE]
> **This project is archived.** It got a final update in December 2026 and is no longer maintained. The code stays here, read-only, for reference.

# Overview
This Streamlit web application allows users to upload a CSV or Excel file and interact with its data using natural language queries. The application uses **OpenCode Zen** (model `big-pickle`) for natural language processing and Pandas / PandasAI for data manipulation.

# Features
Upload a CSV or Excel file.
Chat with the data using natural language queries.
View query results within the application.

# Model / Provider
- Provider: [OpenCode Zen](https://opencode.ai) — OpenAI-compatible API
- Base URL: `https://opencode.ai/zen/v1`
- Model: `big-pickle`
- Client: the `openai` Python package pointed at the Zen base URL (see `opencode_llm.py`)

`big-pickle` is a reasoning model: it returns a `reasoning_content` field and its
reasoning tokens are charged against `max_tokens`. The adapter in
`opencode_llm.py` therefore requests `max_tokens=4096` and clamps any override
to a 2048 floor — smaller budgets get consumed by reasoning and return empty
responses.

The model is **text-only** — no vision, embeddings or audio.

# Installation

Clone this repository.
```bash
git clone https://github.com/Aditya190803/Chat-with-csv.git
```
Install the required dependencies using
```bash
pip install -r requirements.txt
pip install --no-deps pandasai==2.3.2
```
`pandasai` is installed on its own because it pins an old pandas release.
Obtain an API key from OpenCode Zen and put it in a local `.env` file (copy `.env.example`):
```bash
cp .env.example .env
# then edit .env and set:
# OPENCODE_API_KEY=your_key_here
```
`.env` is git-ignored — never commit it. When deploying to Streamlit Cloud you
can instead set `OPENCODE_API_KEY` in the app's **Secrets**.

# Usage
Run the application using
```bash
streamlit run app.py
```
Upload a CSV or Excel file by clicking on "Upload a CSV or Excel file".
Interact with the data by typing queries in the text area provided.
View the query results displayed within the application.
