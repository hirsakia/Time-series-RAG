# Time-Series RAG: Anomaly Detection with NAB Data

This repository contains a Python script (`run_v4.py`) and a Jupyter Notebook (`timeseries_rag_v4.ipynb`) demonstrating a Time-Series Retrieval-Augmented Generation (RAG) pipeline. The system performs anomaly detection on real AWS Cloudwatch metrics and leverages a local Large Language Model (LLM) to generate structured, JSON-formatted root-cause analyses for the most critical anomalies.

## 🚀 Repository Contents & Evolution

While both files focus on the Numenta Anomaly Benchmark (NAB) dataset, the Jupyter Notebook introduces significant robustness and hardening upgrades over the base Python script.

### 1. `run_v4.py` (V4 Architecture)
This script establishes the foundational anomaly detection and LLM-evaluation pipeline. 
* **Core Fixes:** It resolves latency benchmarking by routing test windows to their specific series models, accurately reports actual recency percentages, applies series-level bootstrap resampling for Confidence Intervals (CI), and guards against all-NaN validation scores during Isotonic Regression.
* **Scaling:** Uses standard `StandardScaler` for feature normalization.
* **Scoring:** Implements per-series Local Outlier Factor (LOF) with `k=5`.
* **LLM Integration:** Prompts `llama3.2` with a temperature of 0.1 to analyze the top 5 deduplicated anomalies and output a structured JSON report.

### 2. `timeseries_rag_v4.ipynb` (V7 Robust Architecture)
Despite the filename, this notebook advances the pipeline to a "V7" architecture, introducing strict data-leakage protections and LLM hardening.
* **Robust Scaling (FIX-K):** Replaces `StandardScaler` with `RobustScaler` to mathematically handle training contamination (using Median/IQR) without breaking temporal continuity.
* **Data Leakage Prevention (FIX-A):** Ensures normalization strictly uses min-max values from the train-slice only, preventing future leakage.
* **Refined Scoring:** Increases LOF neighbors to `k=15` and introduces validation-tuned F1 thresholding (`LOF @val-tuned`).
* **LLM Hardening (FIX-I & FIX-J):** * Drops the LLM temperature to `0.0` for mandatory structural consistency.
  * Isolates only "vital features" (`mean`, `max`, `single_max_jump`, `rolling_baseline_dev`) to optimize context limits.
  * Implements robust Regex fallback extraction to handle JSON parsing failures gracefully.

---

## 🧠 System Architecture

### Data Ingestion & Windowing
* **Dataset:** 10 real AWS EC2 series (CPU, disk, network) pulled directly from the NAB GitHub repository.
* **Windowing Strategy:** Continuous sliding windows with a size of 60 and a stride of 12.
* **Splits:** Data is divided into 60/20/20 (Train/Val/Test) splits per series. 

### Feature Extraction
The pipeline extracts 21 features from each time-series window:
* **16 Statistical Features:** Includes mean, std, min, max, slope, peak/trough counts, rolling volatility, kurtosis, and single max jumps.
* **5 Contextual Features:** Includes sine/cosine encoded day-of-week and hour parameters to capture seasonality, plus rolling baseline deviation.

### Anomaly Scoring & Calibration
* **Primary Scorer:** Per-series Local Outlier Factor (LOF).
* **Cold-Start Fallback:** If a series has insufficient training windows (n < 20), it falls back to a weighted kNN approach.
* **Calibration:** Fits an `IsotonicRegression` model on the validation scores to calibrate raw anomaly scores into standardized probabilities.

### Performance & Throughput
* **Speed:** The V7 pipeline achieves an impressive ~264 queries/second.
* **Latency:** Benchmarks show p50/p95/p99 latencies of roughly 3.2ms, 6.5ms, and 12.2ms respectively.

---

## 🛠️ Technology Stack

* **Data Processing & Math:** `numpy`, `pandas`, `scipy` (stats, find_peaks, fft).
* **Machine Learning:** `scikit-learn` (RobustScaler, StandardScaler, LocalOutlierFactor, NearestNeighbors, IsotonicRegression).
* **LLM Orchestration:** `langchain_ollama` (ChatOllama), `langchain_core`.

---

## ⚙️ Setup & Installation

**1. Clone the repository and set up a virtual environment:**
```bash
git clone <your-repo-url>
cd <your-repo-name>
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```
**2. Install dependencies:**
```
bash
pip install numpy pandas scipy scikit-learn langchain-ollama langchain-core jupyter
```
**3. Install and run Ollama:**
Download Ollama from ollama.com. Once installed, pull the required local model:
```
bash
ollama pull llama3.2
```
**4. Run the code:**
To run the base pipeline script:
```
bash
python run_v4.py
```
To run the pipeline notebook:
```
bash
jupyter notebook timeseries_rag.ipynb
```








ource .venv/bin/activate  # On Windows: .venv\Scripts\activate
