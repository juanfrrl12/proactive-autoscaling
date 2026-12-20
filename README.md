# Proactive Cloud Autoscaling via Lightweight LSTM CPU Utilization Forecasting

## Overview

This project investigates whether short-term CPU utilization forecasting can support proactive cloud autoscaling. It uses Google Cluster Trace 2019 workload data to train and evaluate a lightweight Long Short-Term Memory (LSTM) model, compares its forecasting performance against simpler baseline methods, and evaluates its potential as an autoscaling signal through a local simulation.

The project also implements a Flask API that exposes the trained LSTM model for CPU utilization prediction.

## Project Architecture

1. **Data preprocessing:** Extracts and resamples CPU utilization measurements from Google Cluster Trace 2019.
2. **Model training:** Trains a lightweight LSTM model using historical CPU observations.
3. **Model evaluation:** Compares the LSTM against persistence, moving average, and linear regression baselines.
4. **Inference API:** Provides CPU utilization forecasts through a Flask REST API.
5. **Autoscaling simulation:** Compares reactive threshold-based scaling with raw and calibrated LSTM-based forecasting policies.

## Technologies

- Python
- PyTorch
- Pandas and NumPy
- Scikit-learn
- Flask
- Matplotlib
- Google Cluster Trace 2019

## Experimental Results

### Forecasting Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.000344 | 0.000667 | 0.116142 |
| LSTM | 0.000349 | 0.000672 | 0.102177 |
| Moving Average | 0.000391 | 0.000807 | -0.293395 |
| Persistence | 0.000393 | 0.000946 | -0.776063 |

Linear regression slightly outperformed the LSTM, although both performed better than the moving average and persistence baselines.

### Autoscaling Simulation

The raw LSTM policy failed to detect the 50 actual CPU threshold breaches in the test set. Residual-based calibration improved breach detection to 54% recall but introduced false positives.

These results highlight the difficulty of translating forecasting accuracy into reliable autoscaling decisions.

## Project Structure

```text
proactive-autoscaling/
├── data/
│   └── processed/
├── models/
├── results/
│   └── figures/
├── src/
│   ├── app.py
│   ├── autoscaling_calibration_experiment.py
│   ├── autoscaling_controller.py
│   ├── download_data.py
│   ├── evaluate_models.py
│   ├── plot_final_evaluation.py
│   ├── plot_results.py
│   ├── prepare_sequences.py
│   ├── preprocess.py
│   ├── train_lstm.py
│   ├── validation_residual_analysis.py
│   └── verify_data.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Clone the repository:

```bash
git clone https://github.com/juanfrrl12/proactive-autoscaling.git
cd proactive-autoscaling
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The raw Google Cluster Trace dataset is not included in this repository because of its size. Use the data download script in `src/` to retrieve the required dataset.

## Flask API

Start the local inference API:

```bash
python src/app.py
```

The API provides:

- `GET /` — Checks API status.
- `POST /predict` — Returns a five-minute CPU utilization forecast based on the latest 12 observations.

Example request:

```bash
curl -X POST http://127.0.0.1:5000/predict \
-H "Content-Type: application/json" \
-d '{"cpu_usage":[0.0010,0.0011,0.0012,0.0010,0.0013,0.0011,0.0012,0.0010,0.0011,0.0012,0.0011,0.0012]}'
```

## Limitations

This project evaluates the forecasting and autoscaling approach locally. It does not implement a live AWS deployment, CloudWatch integration, or an EC2 Auto Scaling Group. The autoscaling results are based on a simplified simulation and should not be interpreted as measured cloud resource savings or real-world scaling performance.

The evaluation also uses one selected workload instance from a single Google Cluster Trace shard, limiting the generalizability of the findings.

## Future Work

- Evaluate additional workloads and datasets.
- Improve prediction accuracy during sudden CPU utilization spikes.
- Investigate alternative forecasting and calibration methods.
- Validate the autoscaling approach in a real AWS environment.

## Author

Developed as an academic project exploring machine learning-based proactive cloud autoscaling.
