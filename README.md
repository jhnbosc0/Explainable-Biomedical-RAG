# Explainable Biomedical RAG for Hallucination Detection

An explainable Retrieval-Augmented Generation (RAG) research prototype for detecting, verifying, and explaining hallucinated claims in Large Language Model (LLM) responses to biomedical questions.

## 1. Project Overview

Large Language Models can generate convincing biomedical answers containing inaccurate, unsupported, or hallucinated information. This creates challenges when using LLMs to retrieve and interpret scientific literature.

This project proposes a claim-level verification framework that integrates LLM-based answer generation, claim-specific literature retrieval, evidence verification, and citation validation.

The system retrieves relevant passages from **PubMed Central (PMC)** independently for each atomic claim and evaluates whether the retrieved evidence supports the generated response.

This is an academic research prototype and is not intended for clinical diagnosis or medical decision-making.

## 2. Research Objectives

- Generate an initial biomedical answer using an LLM.
- Decompose the generated response into atomic factual claims.
- Retrieve relevant scientific literature independently for each claim.
- Verify claims against their corresponding retrieved evidence.
- Classify claims based on their evidence support.
- Validate source identifiers and claim-to-source mappings programmatically.
- Generate a revised answer containing only segments linked to validated evidence.
- Evaluate retrieval and claim-verification performance using manually annotated data.

## 3. System Architecture

The proposed pipeline follows a claim-level evidence verification approach.

**Pipeline:**

1. Initial LLM Answer Generation
2. Atomic Claim Extraction
3. Claim-Specific PMC Literature Retrieval
4. Independent Passage Ranking
5. Evidence-Based Claim Verification
6. Python-Based Label and Source Validation
7. Citation-Validated Answer Revision

The initial answer and atomic claims are generated before literature retrieval. This allows the system to evaluate the claims against independently retrieved scientific evidence.

## 4. Methodology

### Step 1: Initial Answer Generation

The LLM generates an initial response to the biomedical question before accessing the literature.

### Step 2: Atomic Claim Extraction

The generated response is decomposed into individual factual claims to enable independent verification.

### Step 3: Claim-Specific Literature Retrieval

The system searches PubMed Central separately for each claim and retrieves relevant scientific passages.

### Step 4: Passage Ranking

Retrieved passages are ranked independently for each claim. A claim-to-source mapping is maintained to preserve the relationship between individual claims and their supporting literature.

### Step 5: Evidence Verification

Each claim is evaluated against its own retrieved passages.

The verification labels include:

- Supported
- Partially supported
- Unsupported
- Contradicted

### Step 6: Programmatic Validation

Python validates the generated labels and source identifiers to ensure that evidence references correspond to the appropriate claims.

### Step 7: Answer Revision

The system revises the initial response and renders only answer segments whose citations map to validated evidence.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Language Model API | Groq API |
| LLM | Configurable model (default: openai/gpt-oss-20b) |
| Literature Retrieval | PubMed Central (PMC) |
| Biomedical Database Access | NCBI E-utilities |
| Passage Ranking | TF-IDF lexical baseline |
| Evaluation | Python, manually annotated CSV |

## 6. Installation and Setup

### Requirements

- Python 3.10 or above
- Groq API key
- Contact email for NCBI E-utilities

### Clone the Repository

```bash
git clone https://github.com/jhnbosc0/Explainable-Biomedical-RAG.git
cd Explainable-Biomedical-RAG
```

### Create a Virtual Environment

```bash
py -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Configure API Credentials

Create a file named `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_real_key"
LLM_MODEL = "openai/gpt-oss-20b"
NCBI_EMAIL = "your_email@example.com"
```

Alternatively, configure these values as environment variables.

**Important:** Never upload `secrets.toml`, API keys, or other private credentials to GitHub.

The application does not display or export the API key.

### Run the Application

```bash
python -m streamlit run app.py
```
## System Architecture

![Explainable Biomedical RAG Architecture](architecture/architecture.png)


The application will be accessible through the local Streamlit interface.

## 7. Research Evaluation

The application includes a **Research Evaluation** tab for evaluating retrieval and claim-verification performance using manually annotated data.

### Evaluation Dataset

Download the CSV template from the application and replace the illustrative row with manually reviewed annotations.

Required columns:

| Column | Description |
|---|---|
| question | Original biomedical question |
| claim | Atomic factual claim |
| gold_label | Human-reviewed verification label |
| relevant_pmcids | Semicolon-separated relevant PMCIDs |

Accepted gold labels:

- Supported
- Partially supported
- Unsupported
- Contradicted

### Evaluation Metrics

**Claim Verification Metrics**
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix

**Information Retrieval Metrics**
- Hit@5
- Precision@5
- Reciprocal Rank at 5 (RR@5)

Retrieval metrics depend on sufficiently complete relevant-PMCID annotations and a consistent annotation protocol.

### Experimental Design

For a credible evaluation:

1. Use a fixed held-out biomedical question dataset.
2. Freeze the model version and retrieval settings.
3. Manually adjudicate claim labels.
4. Compare LLM-only, conventional RAG, and the proposed claim-level approach using the same examples.
5. Evaluate retrieval and verification performance independently.

Automated labels should not be treated as medical ground truth.

## 8. Limitations

- TF-IDF is a lexical baseline rather than a biomedical semantic retrieval model.
- PMC search and open-access coverage may omit relevant scientific evidence.
- A claim can be factually correct but remain unsupported by the retrieved passages.
- Model-generated explanations may still contain errors.
- Citation validation checks source identity and claim-to-source mapping, not scientific truth.

## 9. Future Improvements

Potential research extensions include:

- Integrating biomedical semantic retrieval models.
- Improving evidence ranking and retrieval quality.
- Exploring more robust claim-verification models.
- Expanding evaluation using manually annotated biomedical datasets.
- Investigating explainability and reliability scoring at the claim level.

## 10. Research Disclaimer

This project is an academic research prototype developed to investigate explainable hallucination detection and evidence verification in biomedical RAG systems.

It is not a clinical decision support system and should not be used for diagnosis, treatment, or other medical decisions.

---

**Repository:** [Explainable-Biomedical-RAG](https://github.com/jhnbosc0/Explainable-Biomedical-RAG)
