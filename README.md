# STAR Detector Run Control AI Assistant

This repository provides a Retrieval-Augmented Generation (RAG) assistant for STAR Detector Run Control documentation. It supports both local development and deployment on Hugging Face Spaces.

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd star-rag-app
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements_v3.txt
   ```
4. **Run the application:**
   ```bash
   streamlit run app_local.py
   ```
   Place your documents in the `star_docs/` directory.

## Hugging Face Deployment

1. Ensure `app_deployment.py` is present (rename to `app.py` if required by Hugging Face).
2. Use `requirements.txt` for dependencies.
3. Push the repository (including `requirements.txt` and any necessary files) to your Hugging Face Space.
4. The app will build and launch automatically. Use the Hugging Face UI to restart if needed.

## Using the Deployed Hugging Face App

The app is deployed at: [https://huggingface.co/spaces/ankushr330/star-rc-AI-assistant](https://huggingface.co/spaces/ankushr330/star-rc-AI-assistant)

- Open the link in your browser.
- Interact with the assistant via the web interface to ask questions about STAR Detector Run Control documentation.
- If prompted, enter your API keys for LLM providers (see below).
- For updates or troubleshooting, refer to the Hugging Face Space's Logs tab.

## Obtaining and Setting API Keys

To use external LLM providers (Groq, OpenAI, Anthropic, Mistral), you need API keys. Obtain them as follows:

- **Groq:**
  - Sign up at [https://groq.com/](https://groq.com/) and access your dashboard to generate an API key.
- **OpenAI:**
  - Sign up or log in at [https://platform.openai.com/](https://platform.openai.com/) and create an API key from your account settings.
- **Anthropic:**
  - Request access and generate an API key at [https://console.anthropic.com/](https://console.anthropic.com/).
- **Mistral:**
  - Sign up at [https://mistral.ai/](https://mistral.ai/) and obtain your API key from the account dashboard.

**Setting API Keys:**
- **Locally:** Set environment variables in your shell before running the app:
  ```bash
  export GROQ_API_KEY=your_groq_key
  export OPENAI_API_KEY=your_openai_key
  export ANTHROPIC_API_KEY=your_anthropic_key
  export MISTRAL_API_KEY=your_mistral_key
  ```
- **On Hugging Face Spaces:** Go to your Space's Settings > Secrets, and add each key as a secret environment variable (e.g., `GROQ_API_KEY`).

## Requirements Files
- `requirements_v3.txt`: For local development. Contains all dependencies for advanced features.
- `requirements.txt`: For Hugging Face Spaces. Minimal set for cloud deployment.

## Troubleshooting
- Check Hugging Face Logs for missing dependencies or import errors.
- Use the Restart button in the Hugging Face UI or push a new commit to reload the app.
- Ensure documents are in the correct directory (`star_docs/` locally, `/tmp/star_docs/` on Hugging Face if required).
- Set API keys for LLM providers as environment variables locally or in the Hugging Face Space settings.

## File Overview
- `app_local.py`: Local development entry point.
- `app_deployment.py`: Hugging Face deployment entry point.
- `requirements_v3.txt`: Local requirements.
- `requirements.txt`: Hugging Face requirements.
- `star_docs/`: Source documents directory.


