# Explainable Biomedical RAG — updated Streamlit research prototype

## Pipeline order

1. Generate the initial LLM answer and atomic claims **before literature retrieval**.
2. Search PubMed Central (PMC) separately for each claim.
3. Rank passages independently for each claim and retain a claim-to-source mapping.
4. Verify each claim only against its own retrieved passages.
5. Validate labels and source IDs in Python.
6. Revise the answer and render only answer segments whose citations map to validated evidence.
7. Optionally run a manually annotated evaluation CSV for retrieval and claim-label metrics.

## Requirements

- Python 3.10+ recommended
- A Groq API key
- A contact email for NCBI E-utilities

Install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (do not commit it):

```toml
GROQ_API_KEY = "your_real_key"
LLM_MODEL = "openai/gpt-oss-20b"
NCBI_EMAIL = "your_email@example.com"
```

Alternatively, set `GROQ_API_KEY`, `LLM_MODEL`, and `NCBI_EMAIL` as environment variables. The application never displays or exports the API key.

Run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Research evaluation

Open the **Research evaluation** tab and download the CSV template. Replace the illustrative row with manually reviewed annotations.

Required columns:

- `question`: the original biomedical question
- `claim`: one atomic factual claim to verify
- `gold_label`: one of `Supported`, `Partially supported`, `Unsupported`, `Contradicted`
- `relevant_pmcids`: semicolon-separated PMCIDs judged relevant by a human reviewer, e.g. `PMC123456;PMC234567`

The app reports claim-label accuracy, macro precision/recall/F1, a confusion matrix, and retrieval Hit@5, Precision@5 and reciprocal rank at 5 (RR@5). Retrieval metrics are only meaningful when the relevant PMCIDs are complete enough for the evaluation question and the annotation protocol is consistent.

For a credible experiment, use a fixed held-out dataset, freeze the model/version and retrieval settings, manually adjudicate labels, and compare LLM-only, conventional RAG, and this claim-level approach on the same examples. Do not treat automated labels as medical ground truth.

## Limitations

- TF-IDF is a lexical baseline, not a biomedical semantic retriever.
- PMC search and open-access coverage can omit relevant evidence.
- A claim can be correct but unsupported by retrieved passages.
- Model-generated explanations can still be wrong; citation validation checks source identity and claim-to-source mapping, not scientific truth.
- This is a research prototype, not a clinical decision support system.
