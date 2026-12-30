#!/usr/bin/env bash
# Local cluster (Minikube). Needs docker, kubectl, minikube, helm. Tested only as written; adapt versions as needed.
set -euo pipefail
minikube start --cpus=6 --memory=12288 --driver=docker
kubectl create namespace boutique --dry-run=client -o yaml | kubectl apply -f -
echo "cluster ready"
