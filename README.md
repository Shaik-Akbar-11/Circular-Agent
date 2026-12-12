# Circular Agent

A Streamlit + Gemini (`google-genai`) AI agent web application for drafting formal college circulars, previewing/editing them, generating A4 PDFs, and emailing recipients extracted from Excel (`.xlsx`), CSV (`.csv`), or text (`.txt`) files via the **Brevo Transactional Email HTTPS API** (`https://api.brevo.com/v3/smtp/email`) with an explicit single-use HMAC human approval gate.

## Features

- **Manual tool-calling Gemini loop (`google-genai`)**: Automatic function calling is disabled (`AutomaticFunctionCallingConfig(disable=True)`) with `FunctionCallingConfigMode.AUTO` and a 12-step per-turn cap.
- **Persistent SQLite state**: Chat history (`google.genai.types.Content`), current draft, paused `ask_user` state, and send history all persist in SQLite across browser refreshes.
- **Single-use HMAC approval gate**: `send_circular` cannot be called by the AI model and raises `ApprovalRequiredError` unless given a valid, unused HMAC token bound to the exact subject, body, sorted recipients, and test-mode flag.
- **Brevo HTTPS API delivery + PDF attachment**: Sends over HTTPS (`443`, compatible with Render Free) with privacy-preserving `bcc` for multi-recipient dispatches, base64 PDF attachment, batches of 50 with a 2-second delay, one-by-one retry if a batch fails, and full audit logging even on delivery failures.
- **Light & Dark themes + Test mode**: Toggleable Light/Dark UI themes and Test mode (sends only to your verified sender email until a recipient file is uploaded or Test mode is unchecked).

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

### 3. Configure Brevo (HTTPS Transactional Email)

1. Create a free [Brevo](https://www.brevo.com/) account.
2. Verify your sender email under **Senders, Domains & Dedicated IPs -> Senders**.
3. Generate an API v3 key under **SMTP & API -> API Keys**.

### 4. Environment Variables (`.env` or Render)

Copy `.env.example` to `.env` for local runs, or configure the following environment variables in Render:

- `GEMINI_API_KEY`: Your Gemini API key (**required**)
- `GEMINI_MODEL`: Model name (optional, default `gemini-2.5-flash`)
- `BREVO_API_KEY`: Your Brevo API v3 key (**required**)
- `BREVO_SENDER_EMAIL`: Verified Brevo sender email address (**required**, or falls back to `GMAIL_ADDRESS`)
- `BREVO_SENDER_NAME`: Display name for sender (optional, default `Circular Agent`)
- `GMAIL_ADDRESS`: Legacy sender fallback if `BREVO_SENDER_EMAIL` is not set
- `APPROVAL_SECRET`: Optional HMAC secret (auto-generated per process if blank)

## Running Tests & Launching the App

```bash
pytest -v
python -m streamlit run app.py
```

## Known Limitations

- **Later email bounces are not detected**: `"Sent"` in the Dashboard means Brevo accepted the email via API; asynchronous bounce events must be checked in Brevo's transactional logs.
- **Brevo free tier daily limit**: Free Brevo accounts allow up to **300 emails per day** (the app tracks 24-hour recipient counts in SQLite and warns at 250+).
- **Built-in PDF font character set**: `fpdf2` uses the built-in Helvetica font (Latin-1). Common punctuation (`—`, `–`, smart quotes, bullets, ellipsis) is mapped cleanly to ASCII equivalents, while unsupported characters (such as emojis) are replaced with `?`.
