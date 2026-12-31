# Intelligent Medical Assistant
Educational multi-agent prototype. Not for clinical use.

## Architecture
Orchestrator (LangGraph, shared state) -> Image (Gemini) -> Clinical (Groq GPT-OSS) -> Lab (pandas) -> Research (PubMed) -> Verification -> Report.
If image and symptoms conflict, the verifier triggers one more image analysis and literature search; if still unresolved, the report abstains.

Tools: PDF reader, lab flagger, image analyzer, PubMed search. Retries with backoff; fallback models and providers.

## Run
`pip install -r requirements.txt`, put `GROQ_API_KEY` and `GEMINI_API_KEY` in `.streamlit/secrets.toml`, then `streamlit run app.py`.

## Evaluation
Use the Evaluate tab (see RESULTS.md): image F1, lab flag accuracy, citation validity, abstention, latency, tokens, tool success; multi-agent vs single-agent.

## Limitations
Synthetic text cases, not paired with the images. Very small test set. Citation validity checks that PMIDs were retrieved, not that they support the claim. No Grad-CAM (hosted vision model).
