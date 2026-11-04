<div align="center">

# 💳 Real-Time Fraud Detection

**An educational MLOps project for detecting fraudulent transactions with Scikit-learn and XGBoost.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-111111?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

**[🚀 Live Demo](#-live-demonstrations) • [🏗️ Architecture](#-architecture) • [⚙️ Getting Started](#-getting-started) • [📡 API Endpoints](#-api-endpoints)**

</div>

---

<details>
<summary>📚 Full Table of Contents</summary>

- [Overview](#-overview)
- [Live Demonstrations](#-live-demonstrations)
- [Project Overview](#-project-overview)
- [Architecture](#-architecture)
- [Technologies Used](#-technologies-used)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [API Endpoints](#-api-endpoints)
- [MLflow Tracking](#-mlflow-tracking)
- [Docker](#-docker)
- [Evaluation Outputs](#-evaluation-outputs)
- [Continuous Integration](#-continuous-integration)
- [Scope of the Current Implementation](#-scope-of-the-current-implementation)

</details>

---

## 📌 Overview

An educational MLOps project for detecting fraudulent transactions with Scikit-learn and XGBoost. The project combines:

- a FastAPI service for model inference;
- a Streamlit dashboard for manual inspection and transaction simulation;
- Scikit-learn preprocessing pipelines with custom features;
- MLflow experiment tracking during training;
- Docker and Docker Compose support for the API.

> [!NOTE]
> The current implementation is designed as a local demonstration and project presentation. It is not presented as a complete production platform.

---

---

## 🚀 Live Demonstrations

| Component | URL / Access |
| :--- | :--- |
| **FastAPI documentation** | [Swagger UI](https://real-time-fraude-mlop.onrender.com/docs) |
| **Streamlit dashboard** | [Open the application](https://realtimefraudemlop-na4cnq9rg9awyedh8rhqsw.streamlit.app/) |

<br>

### 🖥️ Dashboard Interface Preview

<div align="center">

<table>
<tr>
<td align="center" width="50%">
<b>Live Streaming Simulation</b><br><br>
<img src="reports/Screenshot 2026-11-04 213201.png" alt="Live Streaming Simulation" width="100%" style="border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15);"/>
</td>
<td align="center" width="50%">
<b>Manual Risk Inspector</b><br><br>
<img src="reports/Screenshot 2026-11-04 213458.png" alt="Manual Risk Inspector" width="100%" style="border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15);"/>
</td>
</tr>
</table>

</div>

<br>

> [!WARNING]
> The API is hosted on a free Render instance. If the service has been inactive, the first request may take several seconds while it starts.

---
---

## 🧬 Project Overview

The training script compares two classifiers:

- Logistic Regression;
- XGBoost.

Both classifiers use the same preprocessing pipeline. The custom `FraudFeatureEngineer` transformer adds:

- `IsNight`: identifies transactions between 00:00 and 04:00;
- `AmountPerDistance`: computes the transaction amount relative to the distance from home.

The trained pipelines are saved with Joblib. The FastAPI application loads the XGBoost pipeline when it starts and exposes prediction and history endpoints. The Streamlit dashboard communicates with the API over HTTP.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    D[(data/creditcard.csv)] --> T[src/train.py]
    T --> P[Scikit-learn pipeline]
    P --> M[(models/*.pkl)]
    T --> ML[(MLflow local runs)]
    M --> A[FastAPI]
    A --> H[(data/history.json)]
    S[Streamlit dashboard] -->|HTTP| A
    G[streaming_sim.py] -->|HTTP| A
```

---

## 🧰 Technologies Used

| Area | Technologies |
|---|---|
| 🔌 API | FastAPI, Uvicorn, Pydantic |
| 🤖 Machine learning | Scikit-learn, XGBoost, Pandas, NumPy |
| 💾 Model persistence | Joblib |
| 📊 Experiment tracking | MLflow |
| 📈 Dashboard | Streamlit, Plotly |
| 🖼️ Visual analysis | Matplotlib |
| 🌐 HTTP client and simulation | Requests, Python |
| 🐳 Containerization | Docker, Docker Compose |
| 🔄 Continuous integration | GitHub Actions |

---

## 📂 Repository Structure

```text
real_time_fraude_mlop/
├── data/
│   ├── creditcard.csv              # Transaction dataset
│   └── history.json                # API telemetry history
├── models/
│   ├── logistic_pipeline.pkl       # Trained Logistic Regression pipeline
│   └── xgboost_pipeline.pkl        # Trained XGBoost pipeline used by the API
├── notebook/
│   └── 01_exploratory_analysis.ipynb
├── reports/
│   ├── feature_importance.png      # XGBoost feature importance chart
│   └── model_comparison_roc.png    # ROC curve comparison
├── src/
│   ├── api.py                      # FastAPI application
│   ├── app_dashboard.py            # Streamlit dashboard
│   ├── preprocessing.py            # Feature engineering and preprocessing
│   ├── streaming_sim.py            # Transaction stream simulator
│   └── train.py                    # Model training and MLflow logging
├── .dockerignore
├── .gitignore
├── .github/workflows/ci.yml        # CI workflow
├── docker-compose.yml
├── Dockerfile
├── mlflow.db
├── requirements.txt
└── README.md
```

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.10 or a compatible Python version;
- `pip`;
- Docker and Docker Compose, if you want to use the containerized API.

### Installation

**1. Create a virtual environment**

```bash
python -m venv .venv
```

**2. Activate it**

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

**3. Install the project dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Running the Project Locally

**1. Train the models**

Run this command from the project root:

```bash
python -m src.train
```

The script:

1. reads `data/creditcard.csv`;
2. removes `Class` and `TransactionID` from the input features;
3. creates a stratified 80/20 train/test split;
4. trains Logistic Regression and XGBoost pipelines;
5. prints classification reports and ROC-AUC scores;
6. saves both pipelines under `models/`;
7. generates the comparison charts under `reports/`;
8. logs the experiment information and the XGBoost feature-importance chart with MLflow.

**2. Start the FastAPI service**

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Once the API is running:

- Swagger UI: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>
- root endpoint: <http://localhost:8000/>

The API expects the XGBoost pipeline at:

```text
models/xgboost_pipeline.pkl
```

**3. Start the Streamlit dashboard**

In another terminal, with the virtual environment activated:

```bash
streamlit run src/app_dashboard.py
```

The dashboard currently calls the deployed Render API defined in `src/app_dashboard.py`. It provides two modes:

- **Live Streaming Simulation:** generates transactions, sends them to the API, and displays the returned history and risk indicators;
- **Manual Risk Inspector:** submits a transaction manually and displays its fraud classification and probability.

**4. Run the standalone stream simulator**

With the local API running:

```bash
python -m src.streaming_sim
```

The simulator sends a generated transaction to `http://127.0.0.1:8000/predict` every two seconds.

Stop it with `Ctrl+C`.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Returns a simple online status message. |
| `POST` | `/predict` | Classifies a transaction and appends a summary to `data/history.json`. |
| `GET` | `/history` | Returns the 50 most recent stored transaction records. |
| `DELETE` | `/history/reset` | Clears the stored transaction history. |

<details>
<summary><b>See detailed endpoint reference</b></summary>

### `GET /`

Returns a simple online status message.

### `POST /predict`

Classifies a transaction with the loaded XGBoost pipeline and appends a summary of the result to `data/history.json`.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "TransactionID": "TXN-0001",
    "Amount": 1250.50,
    "Hour": 2,
    "CustomerAge": 34,
    "DistanceToHome": 180.0,
    "IsForeignTransaction": 1,
    "Category": "ecommerce"
  }'
```

Example response:

```json
{
  "is_fraud": 1,
  "fraud_probability": 0.97,
  "status": "Fraudulent"
}
```

The request model validates:

- `Amount >= 0`;
- `0 <= Hour <= 23`;
- `18 <= CustomerAge <= 120`;
- `DistanceToHome >= 0`;
- `IsForeignTransaction` equal to `0` or `1`.

### `GET /history`

Returns the transaction records stored in `data/history.json`. The API keeps the 50 most recent records.

### `DELETE /history/reset`

Clears the stored transaction history.

</details>

---

## 📊 MLflow Tracking

The training code creates or reuses the `fraud_detection_comparison` experiment and records one run for each classifier. It logs:

- the model type;
- the random state;
- the ROC-AUC score;
- the XGBoost feature-importance chart.

The training script uses MLflow's default local tracking location. After training, start the MLflow user interface from the project root with:

```bash
mlflow ui --port 5000
```

Open <http://localhost:5000> to inspect the recorded runs.

> [!NOTE]
> The current Docker Compose configuration does not start an MLflow server.

---

## 🐳 Docker

The provided Dockerfile builds an image for the FastAPI service. To build and start it with Docker Compose:

```bash
docker compose up --build
```

The API is then available at <http://localhost:8000/docs>.

The Compose configuration:

- builds the image from the repository root;
- exposes port `8000`;
- mounts the local `models/` directory at `/app/models`;
- enables unbuffered Python output;
- restarts the API container unless it is explicitly stopped.

> [!NOTE]
> Docker Compose starts the FastAPI service only. The Streamlit dashboard and MLflow user interface are launched separately with their respective commands.

To stop the container:

```bash
docker compose down
```

---

## 🖼️ Evaluation Outputs

The training script produces two visual artifacts, also logged as artifacts during the XGBoost MLflow run:

<table>
<tr>
<td align="center"><b>ROC Curve Comparison</b><br/><img src="reports/model_comparison_roc.png" alt="Model comparison ROC curves" width="400"/></td>
<td align="center"><b>XGBoost Feature Importance</b><br/><img src="reports/feature_importance.png" alt="XGBoost feature importance" width="400"/></td>
</tr>
</table>

---

## 🔄 Continuous Integration

The GitHub Actions workflow in `.github/workflows/ci.yml`:

- installs the dependencies;
- checks basic Python imports;
- builds the Docker image without pushing it.

---

## 🚧 Scope of the Current Implementation

> [!IMPORTANT]
> This repository currently implements a functional demonstration of a fraud detection workflow. The following components are intentionally simple:
>
> - transaction history is stored in a local JSON file;
> - the API uses the local serialized model file;
> - the dashboard URL is defined directly in the Streamlit script;
> - Docker Compose starts the API only;
> - the CI workflow does not include automated API or model tests.
>
> These points describe the current project as implemented and are not presented as features that are already available.
