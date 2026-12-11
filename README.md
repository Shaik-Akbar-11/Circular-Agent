# Circular Agent

A production-quality Streamlit + Gemini (`google-genai`) AI agent web application for drafting formal college circulars, previewing/editing them, generating A4 PDFs, and safely emailing saved recipient groups via Gmail SMTP over SSL with an explicit single-use HMAC human approval gate.

## Features

- **Manual tool-calling Gemini loop (`google-genai`)**: Automatic function calling is disabled (`AutomaticFunctionCallingConfig(disable=True)`) with `FunctionCallingConfigMode.AUTO` and a 12-step per-turn cap.
- **Persistent SQLite state**: Chat history (`google.genai.types.Content`), current draft, selected groups, paused `ask_user` state, saved recipients/groups, and send logs all persist in SQLite across browser refreshes.
- **Single-use HMAC approval gate**: `send_circular` cannot be called by the AI model and raises `ApprovalRequiredError` unless given a valid, unused HMAC token bound to the exact subject, body, sorted recipients, and test-mode flag.
- **Safe BCC delivery + PDF attachment**: Emails are sent from and addressed to `GMAIL_ADDRESS`, with recipients passed only in the SMTP envelope (`to_addrs`) and no `Bcc` header. Batches of 50 with a 2-second delay, per-address refusal logging, and single-address retry on full-batch failure.
- **Test mode ON by default**: Sends only to `GMAIL_ADDRESS` and logs sends as test runs until deliberately turned off with an explicit real-send confirmation.

## Setup

### 1. Create a Python virtual environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get a Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/) and create an API key.
2. Keep `GEMINI_MODEL=gemini-2.5-flash` (default).

### 3. Create a Gmail App Password

Gmail requires an **App Password** (not your normal account password) for SMTP:

1. Enable **2-Step Verification** on your Google Account (`myaccount.google.com` -> Security).
2. Visit **Security -> 2-Step Verification -> App passwords** (or search "App passwords" in Google Account search).
3. Create a new app password (e.g. named `Circular Agent`).
4. Copy the 16-character password (spaces are stripped automatically by `config.py`).

### 4. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required variables:

- `GEMINI_API_KEY`: Your Gemini API key
- `GEMINI_MODEL`: Default `gemini-2.5-flash`
- `GMAIL_ADDRESS`: Sender Gmail address (e.g. `cyberidiot09@gmail.com`)
- `GMAIL_APP_PASSWORD`: 16-character Gmail App Password
- `APPROVAL_SECRET`: Optional HMAC secret (auto-generated per process if blank)

## Running Tests & Launching the App

```bash
pytest -v
streamlit run app.py
```

## Known Limitations

- **Later email bounces are not detected**: `"Sent"` in the delivery report and History page means Gmail's SMTP server accepted the message; asynchronous bounce-back emails arriving later in the sender's inbox are not tracked.
- **Free Gmail daily sending limit**: Standard Gmail accounts allow roughly **500 recipients per rolling 24-hour window**. The app tracks 24-hour recipient counts in SQLite and warns when approaching or exceeding 500.
- **Built-in PDF font character set**: `fpdf2` uses the built-in Helvetica font (Latin-1). Common punctuation (`—`, `–`, smart quotes, bullets, ellipsis) is mapped cleanly to ASCII equivalents, while unsupported characters (such as emojis) are replaced with `?`.
