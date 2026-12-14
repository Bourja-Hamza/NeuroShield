# NeuroShield

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Linux](https://img.shields.io/badge/Platform-Linux-FCC624?logo=linux&logoColor=black)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/SOC-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

NeuroShield is an academic behavioral anomaly detection prototype for Linux. It learns a baseline from normal system telemetry and uses Isolation Forest to flag unusual activity. The goal is to help analysts investigate behavioral signals in a controlled environment.

## Key Features

- Real-time Linux system telemetry collection.
- Filesystem activity monitoring using Watchdog.
- CPU, RAM, disk and network behavioral analysis.
- Unsupervised learning with Isolation Forest.
- Session-based dataset splitting.
- Temporal feature engineering.
- Anomaly score threshold optimization.
- Controlled Red Team / Blue Team experiments.
- Model integrity verification using SHA-256.
- Real-time anomaly logging.
- Interactive Streamlit SOC dashboard.
- Automated software testing and security auditing.

## System Architecture

```mermaid
flowchart TD
    A[Linux System] --> B[Behavior Collector]
    B --> C[Raw Behavioral Dataset]
    C --> D[Data Validation]
    D --> E[Feature Engineering]
    E --> F[Session-Based Splitting]
    F --> G[Isolation Forest Training]
    G --> H[Threshold Calibration]
    H --> I[Model V1]
    I --> J[Controlled Robustness Lab]
    J --> K[Blue Team Optimization]
    K --> L[Model V2]
    B --> M[Live Monitoring Engine]
    L --> M
    M --> N[Anomaly Detection]
    N --> O[JSON Security Logs]
    O --> P[Streamlit SOC Dashboard]
```

## Behavioral Features

| Feature | Description |
|---|---|
| CPU Usage | System CPU utilization |
| RAM Usage | Memory utilization |
| Disk Read Rate | Disk read throughput |
| Disk Write Rate | Disk write throughput |
| File Creation Rate | Files created per second |
| TCP Sockets | Observable non-listening TCP sockets |
| Network Upload | Outgoing network throughput |
| Network Download | Incoming network throughput |

NeuroShield V2 evaluates additional temporal features
based on rolling ten-second windows.

## Dataset

All experimental data was collected in a controlled
local Ubuntu environment.

| Metric | Value |
|---|---:|
| Raw eligible observations | 2,327 |
| Clean observations | 2,157 |
| Independent sessions | 20 |
| Original behavioral features | 8 |
| Training observations | 700 |
| Validation observations | 650 |
| Test observations | 623 |
| Robustness development observations | 184 |

### Normal Scenarios

- Idle system activity
- Web browsing
- Software development
- Legitimate filesystem activity

### Controlled Suspicious Scenarios

- File burst simulation
- Local multiport network activity simulation

All experiments were conducted using harmless test
workloads and controlled local TCP services.

## Machine Learning Pipeline

1. Collect behavioral telemetry.
2. Validate numerical values and timestamps.
3. Refine experimental labels.
4. Split observations by independent sessions.
5. Train Isolation Forest on normal observations.
6. Compute anomaly scores.
7. Calibrate the detection threshold.
8. Evaluate model performance.
9. Analyze weaknesses and optimize the detector.
10. Deploy the selected model for live monitoring.

## Model Evolution

### NeuroShield V1

The baseline model uses eight instantaneous
behavioral features and a fixed Isolation Forest
configuration.

Its main limitation was a high false positive rate,
despite strong detection recall.

### NeuroShield V2

The improved pipeline evaluates:

- Behavioral feature selection.
- Temporal feature engineering.
- Sixteen model configurations.
- Hyperparameter optimization.
- Threshold calibration under a false positive constraint.

The objective is to improve detection reliability
while reducing unnecessary security alerts.

## Experimental Results

### Validation Dataset

| Metric | V1 | V2 |
|---|---:|---:|
| Accuracy | 63.38% | 97.69% |
| Precision | 43.35% | 96.17% |
| Recall | 95.65% | 95.65% |
| F1-score | 59.66% | 95.91% |
| ROC-AUC | 0.6812 | 0.9856 |
| False Positive Rate | 49.36% | 1.50% |
| False Positives | 230 | 7 |

V2 reduced validation false positives by 96.96%
while maintaining the same recall.

### Independent Test Dataset

| Metric | V1 | V2 |
|---|---:|---:|
| Accuracy | 60.51% | 94.22% |
| Precision | 42.17% | 100.00% |
| Recall | 96.69% | 80.11% |
| F1-score | 58.72% | 88.96% |
| ROC-AUC | 0.8547 | 0.9991 |
| False Positive Rate | 54.30% | 0.00% |
| False Positives | 240 | 0 |
| False Negatives | 6 | 36 |

V2 flagged zero of the 442 normal test observations and missed 36 suspicious observations. These measurements describe the held-out sessions in the controlled experiment.

[Aggregate benchmark CSV](reports/final_benchmark.csv) · [V2 test confusion matrix](reports/v2/test/confusion_matrix.png) · [V2 test ROC curve](reports/v2/test/roc_curve.png)

## Red Team / Blue Team Laboratory

### Red Team

Controlled variations of harmless experimental workloads
were used to investigate model sensitivity and robustness.

The initial workload variation provided no evidence of lower recall for V1. The TCP simulation connects only to loopback listeners created by the simulator.

### Blue Team

The defensive optimization process focused on:

- Reducing false positives.
- Improving behavioral discrimination.
- Evaluating temporal representations.
- Optimizing model hyperparameters.
- Calibrating the detection threshold.
- Preserving independent test evaluation.

## SOC Dashboard

The NeuroShield dashboard provides six modules:

| Module | Purpose |
|---|---|
| Overview | Model performance and security overview |
| Live Monitoring | Real-time behavioral telemetry |
| Threat Center | Anomaly investigation and event history |
| ML Analytics | Model evaluation and performance charts |
| Red / Blue Lab | Controlled experimental comparisons |
| System Integrity | Model integrity and configuration |

## Project Structure

| Path | Contents |
|---|---|
| `src/` | Telemetry collection, session splitting, training, evaluation and monitoring |
| `dashboard/`, `.streamlit/` | SOC interface and loopback server configuration |
| `lab/` | Normal activity and controlled workload simulators |
| `data/`, `models/`, `logs/` | Local artifact directories, with placeholders in Git |
| `reports/` | Reviewed aggregate tables and figures, plus ignored local outputs |
| `scripts/` | Environment setup, manifest generation and local security audit |
| `tests/`, `.github/workflows/` | Synthetic unit tests, local artifact tests and GitHub Actions |

## Installation

Use Linux with Bash, Git and CPython 3.14. The reference environment used CPython 3.14.4.

```bash
git clone https://github.com/Bourja-Hamza/NeuroShield.git
cd NeuroShield
NEUROSHIELD_PYTHON=python3.14 bash scripts/setup.sh --locked
source venv/bin/activate
```

The `--locked` mode installs the pinned reference environment, including pip and the development tools. Use `bash scripts/setup.sh` for the runtime dependencies in `requirements.txt`, or `bash scripts/setup.sh --dev` for the unpinned development tooling in `requirements-dev.txt`.

## Rebuild the pipeline on fresh data

Use a separate clone or working copy for a new experiment. The training and evaluation commands write models and reports into that working copy, including report paths used by the archived benchmark figures.

### Collect independent sessions

Run each normal collection command at least three times in sequence with the matching activity on the same authorized host. Keep sessions separate. The dataset builder requires at least three eligible sessions for each of the six scenarios, with at least 100 raw and 60 retained samples per session.

```bash
python src/behavior_collector.py --scenario idle --duration 120 --interval 1
python src/behavior_collector.py --scenario browsing --duration 120 --interval 1
python src/behavior_collector.py --scenario development --duration 120 --interval 1
python src/behavior_collector.py --scenario file_activity --duration 120 --interval 1
```

During idle, leave the host at rest. During browsing and development, perform ordinary activity. For `file_activity`, create or modify synthetic files under `lab/workspace/` or run `python lab/normal/file_activity_simulator.py` in a second terminal and stop it when collection ends.

Run the bundled workload collection on the same host. It records three file-burst sessions and three sessions against simulator-owned loopback TCP listeners, keeping the timing records needed for labeling.

```bash
bash lab/run_collection.sh
```

### Train, evaluate and generate an integrity manifest

```bash
python src/dataset_audit.py
python src/dataset_builder.py
python src/train_model.py
python src/train_v2.py
python src/evaluate_model.py --version v1 --split validation
python src/evaluate_model.py --version v2 --split validation
python src/evaluate_model.py --version v1 --split test
python src/evaluate_model.py --version v2 --split test
bash scripts/create_model_manifest.sh
sha256sum -c reports/local_models.sha256
```

Generate the manifest immediately after training from artifacts you trust. The archived benchmark requires the original private datasets, trained models, metadata and experiment manifest together with the reference Python environment. The public repository retains its aggregate results for inspection. A fresh collection will produce different measurements. If you have the archived files, verify them with `sha256sum -c reports/final_experiment.sha256` before running the benchmark test.

## Run the monitor and dashboard

To browse the published reports, open the dashboard at `http://127.0.0.1:8501`.

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Once models are prepared, start the live monitor in another terminal with the virtual environment activated.

```bash
python src/live_monitor.py --version v2 --duration 600
```

To start both services together, run `./start_neuroshield.sh`. The launcher checks the archived experiment manifest when present or the generated local model manifest in a fresh clone. Set `STREAMLIT_SERVER_PORT` to choose a different port. Use Ctrl+C to stop both processes.

## Tests and CI

```bash
# Public unit tests with synthetic telemetry
python -m pytest tests/ -m 'not integration and not benchmark' -v

# Integration tests with locally generated datasets and models
python -m pytest tests/ -m integration -v

# Exact V2 benchmark check with the original artifacts
python -m pytest tests/ -m benchmark -v
```

GitHub Actions checks Python and Bash syntax, runs the synthetic unit tests, audits code and installed dependencies, and uploads verification reports. Bandit findings are included at every severity. Medium or high findings fail the static analysis step.

## Security Audit

The original experimental run reported 12 passing tests, 2,798 lines reviewed by Bandit, zero medium or high findings, and no known dependency vulnerabilities reported by pip-audit at the time. Recheck current code and dependencies locally.

```bash
python -m pip check
python -m bandit -r src dashboard lab
python -m pip_audit
```

See the [security policy](SECURITY.md) for model provenance, laboratory scope and responsible disclosure.

## Technologies

- Python
- Linux
- NumPy
- Pandas
- Scikit-learn
- Isolation Forest
- Psutil
- Watchdog
- Joblib
- Streamlit
- Plotly
- Matplotlib
- Pytest
- Bandit
- Pip-audit
- Bash
- Git

## Limitations

- Experiments were conducted in a controlled environment.
- The dataset contains a limited number of sessions.
- The network scenario uses local simulated activity.
- Filesystem monitoring is limited to the configured workspace.
- V2 exhibits a recall trade-off on the test dataset.
- Robustness experiments require additional repetitions.
- An anomaly alert does not establish that an attack occurred.
- The prototype does not provide automatic threat blocking.

## Future Improvements

- Multi-host behavioral monitoring.
- Expanded datasets and cross-system validation.
- Process-level behavioral telemetry.
- Advanced temporal anomaly detection.
- Explainable AI for security investigations.
- SIEM integration with Wazuh.
- Cryptographically signed model artifacts.
- Production-grade alert management.

## Author

**Hamza Bourja** — Cybersecurity and Digital Development Engineering Student, ENSA Fes, Morocco. [GitHub profile](https://github.com/Bourja-Hamza)
