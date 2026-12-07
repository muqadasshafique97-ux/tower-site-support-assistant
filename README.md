# Tower Site Support Assistant

A multimodal RAG support chatbot for JazzWorld roaming questions, built with LangChain, Gemini and Streamlit.

## What it does
- Answers from the internal documents (tariffs, troubleshooting, current refund policy, partner networks, FAQs).
- Uses text extracted by OCR from the tariff table image (`data/tariff_table_ocr.txt`).
- Retrieves and shows the original troubleshooting diagram when a connectivity question is asked.
- Accepts an optional billing screenshot and reads it together with the question.
- Never claims a refund is approved; it can only explain the procedure.
- The archived refund policy is intentionally not loaded because it is superseded.

## Run locally
    pip install -r requirements.txt
    export GOOGLE_API_KEY="your key"
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository.
2. On share.streamlit.io choose the repository and `app.py`.
3. In Advanced settings, Secrets, add: `GOOGLE_API_KEY = "your key"`.
4. Deploy and open the link to test.
