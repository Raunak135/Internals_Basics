FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir scikit-learn joblib numpy pandas

COPY data/    data/
COPY src/     src/
COPY models/  models/
COPY results/ results/

ENTRYPOINT ["python", "src/predict_cli.py"]