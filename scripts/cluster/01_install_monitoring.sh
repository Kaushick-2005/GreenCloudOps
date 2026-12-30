#!/usr/bin/env bash
# Prometheus + Grafana (kube-prometheus-stack) and Kepler (energy).
set -euo pipefail
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add kepler https://sustainable-computing-io.github.io/kepler-helm-chart
helm repo update
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  --set prometheus.prometheusSpec.serviceMonitorSelectorNilUsesHelmValues=false
helm upgrade --install kepler kepler/kepler -n kepler --create-namespace \
  --set serviceMonitor.enabled=true --set serviceMonitor.labels.release=monitoring
echo "Prometheus:  kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090"
echo "Grafana:     kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80   (admin / prom-operator)"
echo "NOTE: Kepler needs eBPF / /proc access; on Minikube/WSL it may fall back to its model-based estimator."
echo "      Check the metric name with:  curl -s localhost:9090/api/v1/label/__name__/values | grep kepler"
