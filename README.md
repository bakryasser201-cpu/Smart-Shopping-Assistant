# Smart Shopping Assistant

A machine learning application that predicts online purchase intent, explores historical shopping behavior, and provides a local AI assistant with tool-calling capabilities.

The project combines a trained **Random Forest classifier**, a **Qwen language model running locally through Ollama**, and an interactive **Streamlit** application. It demonstrates an end-to-end workflow from data preparation and model evaluation to AI agent integration and application testing.

## Features

- **Purchase prediction:** Classify shopping sessions using 13 behavioral and contextual features.
- **Analytics dashboard:** Explore historical purchase rates, visitor behavior, monthly trends, and model performance.
- **Local AI assistant:** Ask natural-language questions about the dataset, model, and shopping predictions.
- **Hybrid agent routing:** Handle straightforward requests directly in Python and reserve LLM inference for more complex questions.
- **Input validation:** Prevent predictions when required inputs are missing or invalid.
- **Local execution:** Run the application without a cloud LLM API.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application and model development |
| scikit-learn | Preprocessing, classification, and evaluation |
| pandas | Dataset processing and analysis |
| Joblib | Model pipeline serialization |
| Streamlit | Interactive web application |
| Ollama | Local LLM inference |
| Qwen3.5 4B (Q4_K_M) | Natural-language interaction and tool calling |

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Application]
    UI --> D[Analytics Dashboard]
    UI --> P[Purchase Prediction]
    UI --> A[AI Assistant]
    D --> DF[Data and Model Functions]
    P --> M[Saved ML Pipeline]
    A --> R[Hybrid Request Router]
    R -->|Direct requests| T[Approved Python Tools]
    R -->|Complex requests| Q[Qwen via Ollama]
    Q <-->|Tool calling| T
    T --> DF
    T --> M
    DF --> DS[(Shopping Dataset)]
```

The Random Forest model performs purchase classification. Qwen handles natural-language requests, selects tools when necessary, and explains their results. The dashboard and prediction form can operate independently of the language model.

### AI Agent Tools

| Tool | Function |
| --- | --- |
| `predict_purchase` | Validate inputs and generate a purchase prediction |
| `get_model_info` | Retrieve model configuration and selected features |
| `get_purchase_statistics` | Retrieve overall session and purchase statistics |
| `get_visitor_statistics` | Compare historical purchase rates by visitor type |
| `get_monthly_statistics` | Retrieve historical monthly purchase rates |
| `get_model_performance` | Retrieve development cross-validation metrics |

## Dataset

The project uses the [UCI Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

Dataset credit: Sakar, C. & Kastro, Y. (2018), *Online Shoppers Purchasing Intention Dataset*, UCI Machine Learning Repository, [DOI: 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processed CSV files are derived from the original dataset using the preprocessing described below.

- 12,330 shopping sessions
- 17 original input features and a Boolean target (`Revenue`)
- 1,908 purchase sessions (15.47%)
- 10,422 non-purchase sessions (84.53%)
- 13 selected features in the final model

Preprocessing includes categorical one-hot encoding, conversion of the weekend indicator to a binary value, and grouped data splitting to keep identical selected-feature groups together. `PageValues` was excluded to reduce potential target leakage.

## Model Development and Evaluation

Three classifiers were compared using three-fold stratified group cross-validation on the training partition.

| Model | Accuracy | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: | ---: |
| Decision Tree | 60.40% | 25.71% | 82.25% | 39.15% |
| Random Forest | 70.54% | 30.13% | 68.43% | **41.82%** |
| Gradient Boosting | 84.25% | 44.70% | 7.66% | 13.04% |

Random Forest was selected based on its F1 score rather than accuracy alone, because purchases represent a minority of the dataset.

### Final optimized Random Forest

| Metric | Development CV result |
| --- | ---: |
| Accuracy | 71.82% |
| Precision | 31.24% |
| Recall | 68.30% |
| F1 score | 42.85% |

The final pipeline uses 300 trees, maximum depth 15, minimum 5 samples per leaf, balanced class weights, and a classification threshold of 0.50.

These are development cross-validation results, not independent test-set results. The final optimized model has not received a new independent holdout evaluation, and its prediction scores are not calibrated probabilities.

## AI Agent Performance Optimization

The original design used two LLM calls for tool-based requests: one to select a tool and another to generate a response. The optimized hybrid router handles complete predictions and straightforward factual requests directly in Python.

| Request | Before | After | Latency reduction |
| --- | ---: | ---: | ---: |
| Purchase statistics | 95.703 s | 0.024 s | 99.97% |
| Complete purchase prediction | 101.444 s | 0.287 s | 99.72% |

Both optimized request paths reduced LLM calls from two to zero. Stable tool results can also be cached, while predictions remain session-specific.

These timings were measured during local project development on CPU-based inference. They are workload- and hardware-dependent, not general performance guarantees. Complex requests using native Qwen inference remain substantially slower.

## Getting Started

### Prerequisites

- Python
- Ollama with the Qwen model configured for this project (required for LLM-based assistant requests)
- A local copy of the repository, its dataset, and the saved model pipeline

### Installation

From the project directory, create a virtual environment and install dependencies.

**Windows**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit. For native AI assistant requests, start Ollama and ensure the model identifier configured in the application matches a locally installed model. Use `ollama list` to check installed models.

The application expects the saved pipeline at `models/best_model.joblib`. Include the required dataset and generated model artifacts on your local machine as expected by the project scripts.

## Project Structure

Key files:

```text
app.py                    # Streamlit interface
agent.py                  # Hybrid AI agent and session memory
agent_tools.py            # Approved tool implementations
data_functions.py         # Dataset statistics
model_functions.py        # Input validation and prediction
explore_data.py           # Dataset exploration
analyze_data.py           # Data analysis
preprocess_data.py        # Feature preparation
train_model.py            # Initial model training
evaluate_model.py         # Initial model evaluation
optimize_models.py        # Model comparison and tuning
final_optimize_model.py   # Final Random Forest optimization
save_model.py             # Pipeline serialization
models/best_model.joblib  # Saved trained pipeline
test_ollama.py            # Ollama connection test
test_agent_tools.py       # Tool tests
test_agent.py             # Agent tests
test_integration.py       # Application integration tests
requirements.txt          # Python dependencies
README.md                 # Project documentation
```

## Testing

Recorded final development verification:

- 6 direct tool tests passed
- 12 agent tests passed
- 9 integration tests passed
- 27/27 automated tests passed in total
- A native Qwen explanatory request also passed
- All three Streamlit pages were checked locally, including a prediction matching the direct model output

## Limitations and Future Improvements

- Conduct a new independent evaluation of the final optimized model.
- Investigate probability calibration and further improvements to minority-class precision.
- Reduce latency for analytical requests that require local LLM inference.
- Evaluate the system on live e-commerce data before production use.
- Add persistent conversation history and deployment configuration if required.

## Project Contributor

**Abobakr Yasser Bahgat** — Computer Science student at the Arab Academy for Science, Technology & Maritime Transport (AAST).

- [GitHub](https://github.com/bakryasser201-cpu)
- [LinkedIn](https://www.linkedin.com/in/bakr-yasser-1a612b407)
