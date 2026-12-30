#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
docker build -t greencloudops:latest -f docker/Dockerfile .
minikube image load greencloudops:latest
kubectl apply -f k8s/greencloudops.yaml
echo "dashboard: minikube service -n greencloudops gco-dashboard"
