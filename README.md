# DataPilot — Evidence-First GenAI Data Scientist

### From Raw Data to Verified Insights. From Machine Learning to Intelligent Reporting.

<p align="center">

**An end-to-end Data Science workbench combining automated data analysis, statistical reasoning, machine learning, explainability, and locally running Generative AI.**

</p>

DataPilot transforms raw CSV and Excel datasets into structured analytical findings, predictive models, explainable results, evidence-backed AI conversations, and professional reports — all through one interactive Streamlit application.

Its defining principle is simple:

> **Python computes the evidence. Machine Learning discovers patterns. Generative AI explains the findings.**

Unlike conventional AI-powered data chatbots, DataPilot separates numerical computation from language generation. Analytical findings are calculated by dedicated Python modules, organized into a structured Evidence Package, and passed to a locally running LLM for natural-language interpretation.

The result is an **evidence-first AI Data Scientist** designed to make data analysis more accessible, interpretable, and auditable.

---

## Table of Contents

- [Why DataPilot?](#-why-datapilot)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [System Architecture](#-system-architecture)
- [End-to-End Workflow](#-end-to-end-workflow)
- [Machine Learning Implementation](#-machine-learning-implementation)
- [Statistical Analysis Engine](#-statistical-analysis-engine)
- [GenAI Implementation — Local LLM](#-genai-implementation--local-llm)
- [Evidence-First Intelligence](#-evidence-first-intelligence)
- [AI Analyst and Dataset Q&A](#-ai-analyst-and-dataset-qa)
- [Automated Reporting](#-automated-reporting)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Running DataPilot](#-running-datapilot)
- [Testing](#-testing)
- [Screenshots](#-screenshots)
- [Limitations and Engineering Trade-offs](#-limitations-and-engineering-trade-offs)
- [Future Scope](#-future-scope)
- [Author](#-author)

---

## 🚀 Why DataPilot?

Traditional data analysis involves several disconnected stages:

- Understanding and profiling raw datasets.
- Identifying missing values and data-quality issues.
- Performing exploratory and statistical analysis.
- Building and evaluating machine-learning models.
- Interpreting analytical results.
- Preparing reports and communicating findings.

These activities often require switching between multiple tools and writing repetitive code.

Simply connecting an LLM to a dataset does not solve the problem. Language models can produce convincing explanations while generating unsupported numerical claims.

### The DataPilot Approach

DataPilot combines conventional Data Science with Generative AI through a modular architecture.

| Conventional Approach | DataPilot Approach |
|---|---|
| Manual dataset inspection | Automated profiling |
| Separate analysis workflows | Integrated analytical pipeline |
| Manual statistical calculations | Dedicated statistical engine |
| Manual ML experimentation | Automated candidate-model training |
| Difficult result interpretation | Evidence-grounded GenAI explanations |
| Repetitive reporting | Structured report generation |

**The core innovation is the separation of computation and interpretation.**

The analytical engine produces the numbers. The Evidence Layer organizes them. The local LLM communicates their meaning.

---

## ✨ Key Features

### 1. Automated Data Ingestion and Profiling
- Upload CSV and Excel datasets.
- Multi-encoding CSV support.
- Dataset dimensions and memory analysis.
- Numerical, categorical, and datetime column identification.
- Missing-value and duplicate analysis.
- Descriptive statistics and dataset summaries.

### 2. Data Quality and Cleaning
- Missing-value detection.
- Duplicate-row identification.
- Constant-column detection.
- High-cardinality categorical-column detection.
- Interactive data-cleaning operations.
- Multiple missing-value handling strategies.

### 3. Exploratory Data Analysis
- Numerical distributions.
- Categorical frequency analysis.
- Pearson and Spearman correlation matrices.
- Relationship exploration.
- Grouped statistical summaries.
- Automated analytical findings.

### 4. Statistical Analysis
- Pearson correlation.
- Spearman rank correlation.
- Chi-square independence testing.
- Independent two-sample t-tests.
- One-way ANOVA.
- Bonferroni multiple-testing correction.
- Statistical warnings and interpretation limitations.

### 5. Machine Learning Lab
- Automatic classification/regression detection.
- Numerical and categorical feature preprocessing.
- Multiple candidate models.
- Train/test evaluation.
- K-fold cross-validation.
- Classification and regression metrics.
- Feature importance and optional SHAP analysis.

### 6. Evidence-First GenAI Analyst
- Locally hosted LLM using Ollama.
- Gemma 3 (4B) integration.
- Evidence-grounded natural-language insights.
- Dataset-related conversational Q&A.
- Intent-based evidence selection.
- Evidence ID validation.
- Graceful fallback when Ollama is unavailable.

### 7. Automated Reporting
- Structured analytical reports.
- AI-assisted executive summaries.
- Dataset and statistical findings.
- ML performance summaries.
- Evidence references.
- Markdown, HTML, and PDF exports.

---

## 🛠 Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Application Framework | Streamlit |
| Data Manipulation | Pandas, NumPy |
| Statistical Computing | SciPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Data Visualization | Plotly, Matplotlib |
| Generative AI | Gemma 3 (4B) |
| Local LLM Runtime | Ollama |
| LLM Communication | Python `urllib.request` |
| Report Generation | Markdown, HTML, ReportLab |
| Configuration | python-dotenv |
| Testing | pytest, pytest-cov |

**Architecture philosophy:** Modular Python-based analytical engines combined with a locally hosted language model.

No paid third-party LLM API or dedicated LLM SDK is required by the current GenAI implementation.

---

## 🏗 System Architecture

DataPilot follows a modular architecture that separates the user interface, analytical processing, machine learning, evidence management, and language-model interaction.

```mermaid
flowchart TD
    A["User Uploads CSV / Excel"] --> B["Streamlit Application"]
    B --> C["Dataset Manager"]
    C --> D["Data Profiler"]
    D --> E["Data Quality Engine"]
    E --> F["Exploratory Data Analysis"]

    F --> G["Statistical Analysis Engine"]
    F --> H["Machine Learning Engine"]

    G --> I["Evidence Layer"]
    H --> I
    D --> I
    F --> I

    I --> J["Evidence Package"]
    J --> K["Evidence Inspector"]
    J --> L["GenAI Analyst"]

    L <--> M["Ollama Local HTTP API"]
    M <--> N["Gemma 3 4B"]

    L --> O["Evidence ID Validation"]
    O --> P["Insights and Dataset Q&A"]

    J --> Q["Report Generator"]
    L -.-> Q
    Q --> R["Markdown / HTML / PDF"]
```

### Architectural Responsibilities

| Layer | Responsibility |
|---|---|
| Presentation Layer | Streamlit UI, navigation, user interaction |
| Data Layer | Dataset ingestion, validation, profiling |
| Analytical Layer | EDA, statistical calculations and cleaning |
| ML Layer | Preprocessing, model training and evaluation |
| Evidence Layer | Structured analytical results and validation |
| GenAI Layer | Local LLM communication and natural-language interpretation |
| Reporting Layer | Structured reports and downloadable exports |

---

## 🔄 End-to-End Workflow

DataPilot follows an integrated analytical workflow:

```text
       CSV / EXCEL UPLOAD
                |
                v
       DATASET PROFILING
                |
                v
       DATA QUALITY CHECKS
                |
                v
       EXPLORATORY ANALYSIS
                |
                v
       STATISTICAL ANALYSIS
                |
                v
       MACHINE LEARNING
                |
                v
       FEATURE IMPORTANCE
                |
                v
       EVIDENCE GENERATION
                |
                v
       LOCAL GENAI ANALYST
                |
         +------+------+
         |      |      |
         v      v      v
      INSIGHTS Q&A   REPORTS
```

Each stage produces structured outputs that can be consumed by subsequent components.

---

## 🤖 Machine Learning Implementation

Implemented primarily in:

- `modules/ml_engine.py`
- `modules/feature_importance.py`
- `ui/ml_lab.py`

DataPilot provides an integrated machine-learning workflow for suitable classification and regression problems.

### 1. Problem-Type Detection

The system identifies whether a selected prediction target represents:

- Binary classification.
- Multiclass classification.
- Regression.

An optional manual override allows users to specify the problem type.

### 2. Feature Identification

The ML engine identifies numerical and categorical predictors while excluding unsuitable features such as:

- The selected target.
- Constant columns.
- High-cardinality categorical columns.
- Datetime or unusable columns.

### 3. Leakage-Aware Preprocessing

DataPilot uses Scikit-learn preprocessing pipelines and a `ColumnTransformer`.

**Numerical features**
- Median imputation.
- Standard scaling.

**Categorical features**
- Most-frequent-value imputation.
- One-hot encoding.
- Unknown-category handling.

The preprocessing pipeline is fitted on training data rather than the complete dataset, helping prevent preprocessing leakage into the test set.

### 4. Model Training

| Problem | Candidate Models |
|---|---|
| Classification | Logistic Regression |
| Classification | Random Forest Classifier |
| Classification | XGBoost Classifier (optional) |
| Regression | Linear Regression |
| Regression | Random Forest Regressor |
| Regression | XGBoost Regressor (optional) |

Model availability depends on the selected task and installed dependencies.

### 5. Model Evaluation

**Classification metrics**
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC where applicable
- Confusion Matrix
- Classification Report

**Regression metrics**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Cross-validation is also used to evaluate model performance across multiple folds when the dataset is suitable.

### 6. Model Explainability

DataPilot provides feature-importance analysis using:

- Tree-based feature importance.
- Absolute model coefficients.
- Mapping encoded features back to their original feature names.
- Optional SHAP-based feature importance.

The resulting model metrics and feature-importance findings can be incorporated into the Evidence Package.

---

## 📊 Statistical Analysis Engine

Implemented in `modules/statistics.py`.

DataPilot provides dedicated statistical methods rather than relying on the language model for calculations.

| Statistical Method | Purpose |
|---|---|
| Pearson Correlation | Measures linear association |
| Spearman Correlation | Measures monotonic rank association |
| Chi-Square Test | Tests independence between categorical variables |
| Independent T-Test | Compares two independent groups |
| One-Way ANOVA | Compares three or more groups |

### Additional Statistical Safeguards

- Minimum sample-size checks.
- Group-size validation.
- Expected-frequency checks for Chi-square tests.
- Assumption-related warnings.
- Bonferroni correction for multiple testing.
- Explicit warnings against interpreting correlation as causation.

Statistical outputs are passed into the Evidence Layer for inspection and downstream interpretation.

---

## 🧠 GenAI Implementation — Local LLM

One of the most important engineering decisions in DataPilot was integrating Generative AI without relying on expensive hosted LLM APIs.

### Why Local GenAI?

During development, hardware limitations and budget constraints influenced the choice of language model.

Instead of depending on paid services such as hosted OpenAI or Anthropic APIs, DataPilot uses:

| Component | Implementation |
|---|---|
| Model | Gemma 3 (4B parameters) |
| Model Identifier | `gemma3:4b` |
| Runtime | Ollama |
| Communication | Local HTTP API |
| Endpoint | `/api/chat` |
| Python Client | Standard library `urllib.request` |
| Configuration | Environment variables / `.env` |

The local model runs on the user's machine, avoiding per-request hosted API charges.

### Why Gemma 3 (4B)?

Gemma 3 4B was selected as a practical compromise between model capability and available hardware resources.

Larger models generally require more memory and computational resources. Running them locally on constrained hardware can result in slow inference or memory limitations.

The choice of a smaller model made local experimentation and integration possible without introducing recurring API expenses.

**An important distinction:** The DataPilot analytical architecture is not tied to Gemma 3. The LLM is an interchangeable interpretation component. More capable models can be evaluated when suitable hardware or inference infrastructure becomes available, potentially improving reasoning and response quality.

The statistical engine, ML pipelines, and Evidence Layer remain independent of that model choice.

### How GenAI Works in DataPilot

```mermaid
flowchart TD
    A["User Question"] --> B["Intent Classification"]
    B --> C["Evidence Selection"]
    C --> D["Compact JSON Context"]
    D --> E["Local Ollama API"]
    E --> F["Gemma 3 4B"]
    F --> G["Structured JSON Response"]
    G --> H["Evidence ID Validation"]
    H --> I["Verified References"]
    I --> J["Natural Language Answer"]
```

### 1. Local Model Communication

`modules/genai.py` implements communication with Ollama using Python's built-in `urllib.request`.

This avoids requiring a dedicated third-party LLM SDK.

The application sends requests to the local Ollama HTTP API, receives structured model responses, and processes them within the application.

### 2. Intent Classification

Before generating a response, DataPilot classifies user questions into analytical intents.

The implementation supports 11 intent categories:

- Dataset overview
- Data quality
- Exploratory data analysis
- Correlation
- Statistical analysis
- Machine learning
- Feature importance
- Model performance
- Interpretation
- General analysis
- Out-of-scope queries

This helps select relevant evidence instead of sending the entire analytical context for every question.

### 3. Structured JSON Generation

The model is instructed to return a structured JSON response containing:

- Answer content.
- Referenced evidence IDs.
- Limitations.
- Classified intent.

Generation uses a zero-temperature setting and JSON response formatting to encourage consistent structured output.

### 4. Context and Request Controls

The implementation includes bounded inputs and context:

- Evidence context capped at 6,000 characters.
- User questions truncated to 500 characters.
- Conversation history limited to five turns.
- History context capped at 3,000 characters.

These limits help control inference cost, context size, and unnecessary model input.

### 5. Graceful Fallback

GenAI is an optional interpretation layer.

If Ollama is unavailable or not configured, DataPilot can still perform its core data profiling, statistical analysis, ML processing, evidence inspection, and deterministic report generation.

---

## 🔍 Evidence-First Intelligence

This is the central differentiator of DataPilot.

A conventional LLM-based data chatbot may generate numerical claims without actually computing them.

DataPilot addresses this by introducing a structured Evidence Layer.

### How It Works

**Step 1 — Compute**

Python performs the actual calculations using Pandas, NumPy, SciPy, Scikit-learn, and other analytical libraries.

**Step 2 — Organize**

The Evidence Layer collects analytical findings into a structured JSON package.

Evidence is categorized into:

- Dataset
- Quality
- EDA
- Statistical
- Machine Learning
- Feature Importance

**Step 3 — Interpret**

The GenAI layer receives compact evidence summaries rather than raw dataset rows.

**Step 4 — Validate**

Every evidence ID cited by the LLM is checked against the actual Evidence Package.

Unrecognized references are removed before the answer is displayed.

### Example

**User Question:**

"Which factors are associated with customer churn?"

**Analytical Engine:**

Computes relevant relationships, statistical findings, model metrics, and feature-importance results.

**Evidence Layer:**

Stores the calculated findings with their identifiers, categories, metrics, and caveats.

**GenAI Analyst:**

Uses the available evidence to explain the findings in natural language.

> The model explains the analytical results; it does not independently calculate the statistical values.

This design improves traceability and reduces unsupported numerical claims. It does not eliminate all possible LLM hallucinations, so generated explanations still require appropriate interpretation and review.

---

## 💬 AI Analyst and Dataset Q&A

Implemented in:

- `ui/ai_analyst.py`
- `modules/evidence.py`
- `modules/genai.py`

The AI Analyst provides an interactive interface for understanding the results of a completed analysis.

### Evidence Inspector

The interface organizes analytical findings into seven sections:

1. Dataset
2. Statistical
3. ML Evidence
4. Feature Importance
5. Warnings
6. Evidence Inspector
7. AI Analyst

Users can inspect the Evidence Package, review validation information, view evidence categories, inspect JSON previews, and download the complete evidence package.

### Ask Your Data

The conversational interface supports:

- One-click key-insight generation.
- Evidence-aware suggested questions.
- Multi-turn dataset conversations.
- Inline evidence references.
- Expandable supporting evidence cards.
- Markdown and JSON conversation exports.

The purpose is to make technical analytical findings understandable without hiding the calculations behind an LLM response.

---

## 📄 Automated Reporting

Implemented in:

- `modules/report_generator.py`
- `ui/report.py`

DataPilot generates structured reports containing:

1. Report metadata.
2. Executive summary.
3. Dataset overview.
4. Data quality assessment.
5. Exploratory data analysis.
6. Statistical analysis.
7. Machine-learning analysis.
8. Feature importance.
9. Conclusion.
10. Limitations and evidence references.

The executive summary and conclusion can use one bounded local Ollama generation call. Deterministic fallback content is available when the LLM is unavailable.

### Export Formats

| Format | Description |
|---|---|
| Markdown | Structured and readable analytical report |
| HTML | Self-contained report with styling and embedded charts |
| PDF | Formatted report using ReportLab when installed |

Reports include evidence references to help connect generated explanations with the underlying analytical findings.

---

## 📁 Project Structure

```text
DataPilot/
│
├── app.py
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── data/
│   └── student_performance.csv     # Synthetic sample dataset (other datasets excluded)
│
├── screenshots/                    # Verified application UI screenshots
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── profiler.py
│   ├── cleaner.py
│   ├── eda.py
│   ├── statistics.py
│   ├── ml_engine.py
│   ├── feature_importance.py
│   ├── evidence.py
│   ├── genai.py
│   └── report_generator.py
│
├── ui/
│   ├── overview.py
│   ├── exploration.py
│   ├── stats_page.py
│   ├── ml_lab.py
│   ├── ai_analyst.py
│   └── report.py
│
├── utils/
│   ├── __init__.py
│   ├── validators.py
│   └── helpers.py
│
└── tests/
    ├── __init__.py
    ├── test_cleaner.py
    ├── test_data_loader.py
    ├── test_eda.py
    ├── test_evidence.py
    ├── test_genai.py
    ├── test_helpers.py
    ├── test_ml_engine.py
    ├── test_profiler.py
    ├── test_report_generator.py
    ├── test_statistics.py
    ├── test_ui_regressions.py
    └── test_validators.py
```

*The structure above matches the public project layout; private datasets in `data/`, `.env`, caches, and local backups are excluded via `.gitignore`.*

---

## ⚙ Installation and Setup

### Prerequisites

- Windows 10/11 or a compatible Python environment.
- Python 3.10 or newer.
- Git.
- Ollama (only required for local GenAI functionality).

### 1. Clone the Repository

```powershell
git clone https://github.com/markyyy2004/DataPilot.git
cd DataPilot
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Ollama

Install Ollama from:

https://ollama.com/download

Pull the default model:

```powershell
ollama pull gemma3:4b
```

Verify the installation:

```powershell
ollama list
```

### 5. Configure Environment Variables

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Default configuration:

```ini
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=gemma3:4b
OLLAMA_MAX_TOKENS=1024
OLLAMA_TIMEOUT=120
```

Optional application configuration:

```ini
DATAPILOT_MAX_UPLOAD_MB=50
```

Keep `.env` private. Only the placeholder template `.env.example` should be published.

---

## ▶ Running DataPilot

Ensure Ollama is running and the selected model is available.

Start the application:

```powershell
streamlit run app.py
```

Open the local application:

```text
http://localhost:8501
```

### Recommended User Workflow

1. Upload a CSV or Excel dataset.
2. Review the automated dataset profile.
3. Inspect and clean data-quality issues.
4. Explore distributions and correlations.
5. Run statistical analysis.
6. Select a prediction target in the ML Lab.
7. Train and compare candidate models.
8. Inspect the Evidence Package.
9. Generate AI insights or ask questions about the analysis.
10. Export the analytical report.

---

## 🧪 Testing

DataPilot includes a pytest-based test suite covering its major application modules.

Run all tests:

```powershell
pytest -q
```

Run with coverage:

```powershell
pytest --cov=modules --cov=utils
```

Test coverage includes:

- Data loading and validation.
- Data cleaning.
- Dataset profiling.
- EDA.
- Statistical calculations.
- Evidence construction and validation.
- GenAI behavior.
- ML processing.
- Report generation.
- Shared utility functions.
- Streamlit UI regression checks.

The test suite passes **597 tests** across `tests/` (verified locally with `pytest -q`).

---

## 📸 Screenshots

All screenshots below were captured directly from the live DataPilot Streamlit interface using the synthetic sample dataset `data/student_performance.csv`.

### Main Dashboard & Dataset Profiling

| Main Dashboard (`Home`) | Dataset Upload & Overview |
|---|---|
| ![Main Dashboard](screenshots/dashboard.png) | ![Dataset Profiling](screenshots/data-profiling.png) |

### Data Quality & Exploratory Data Analysis

| Data Quality Report | Numerical Analysis & Distributions |
|---|---|
| ![Data Quality](screenshots/data-quality.png) | ![Exploratory Analysis](screenshots/exploratory-analysis.png) |

### Statistical Analysis & Machine Learning Lab

| Statistical Analysis (`Correlation`) | ML Lab (Single-Model View) |
|---|---|
| ![Statistical Analysis](screenshots/statistical-analysis.png) | ![Machine Learning](screenshots/machine-learning.png) |

| ML Lab (Multi-Model Comparison) | Evidence Inspector |
|---|---|
| ![ML Multi-Model Comparison](screenshots/ml-multi-model.png) | ![Evidence Inspector](screenshots/evidence-inspector.png) |

### AI Analyst & Report Generation

| AI Analyst (`Ask DataPilot` UI) | Report Generation & Export |
|---|---|
| ![AI Analyst](screenshots/ai-analyst.png) | ![Report Generation](screenshots/report-generation.png) |

*(Note: `ai-analyst.png` and `report-generation.png` show the application with local Ollama offline — deterministic Evidence Layer inspection, suggested questions, and Markdown/HTML/PDF report generation continue functioning without an active LLM server.)*

---

## ⚖ Limitations and Engineering Trade-offs

DataPilot is designed as a practical local analytical workbench, with some deliberate trade-offs.

### 1. Local LLM Hardware Requirements

The current implementation uses Gemma 3 4B through Ollama to accommodate limited local computing resources.

Larger language models may offer stronger reasoning and generation quality, but require more memory and processing capacity. Their actual performance must be benchmarked in the intended deployment environment.

### 2. In-Memory Analysis

The current Streamlit workflow relies on in-memory data processing and session state. Very large datasets may require optimization.

### 3. LLM Response Quality

The evidence-first architecture improves traceability, but does not guarantee that every generated explanation is correct. Human review remains important.

### 4. Model Selection

The current ML workflow supports selected Scikit-learn models and optional XGBoost. Advanced AutoML, extensive hyperparameter optimization, and deep-learning workflows are outside the current scope.

### 5. Optional Dependencies

- XGBoost requires the optional `xgboost` package.
- SHAP explanations require `shap`.
- PDF generation requires `reportlab`.

---

## 🔭 Future Scope

Potential areas for further development include:

- Advanced AutoML and hyperparameter optimization.
- More capable local and hosted LLM backends.
- GPU-accelerated inference.
- Persistent analysis workspaces.
- Semantic retrieval over larger Evidence Packages.
- Advanced anomaly detection.
- Time-series analysis.
- Natural-language analytical query expansion.
- Multi-dataset comparison.
- Scalable deployment and background processing.
- Richer PDF reports and customizable branding.

The modular architecture provides a foundation for experimenting with these capabilities without coupling the analytical pipeline to a specific LLM.

---

## 👨‍💻 Author

**Dakshini Sengupta**

B.Tech Computer Science & Engineering | Aspiring AI/ML Engineer

Interested in Data Science, Machine Learning, Generative AI, and building practical AI applications.

GitHub: [@markyyy2004](https://github.com/markyyy2004)

---

## ⭐ Final Note

DataPilot demonstrates how traditional Data Science and Generative AI can complement each other.

Rather than asking an LLM to perform every analytical task, the platform uses dedicated Python engines for computation and a local language model for interpretation.

**Compute with Data Science. Explain with GenAI. Ground insights in evidence.**

### DataPilot — Turning Data into Evidence-Based Intelligence.
