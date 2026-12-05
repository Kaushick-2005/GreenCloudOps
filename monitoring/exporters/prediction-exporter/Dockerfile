FROM python:3.12-slim
WORKDIR /app
COPY prediction_exporter.py /app/prediction_exporter.py
COPY experiment_xgboost_predictions.csv /app/experiment_xgboost_predictions.csv
EXPOSE 9108
CMD ["python", "-u", "/app/prediction_exporter.py"]
