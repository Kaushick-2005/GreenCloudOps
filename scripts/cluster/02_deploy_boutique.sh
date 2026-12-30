#!/usr/bin/env bash
# Google Online Boutique (microservices-demo) into namespace `boutique`.
set -euo pipefail
kubectl apply -n boutique -f https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/main/release/kubernetes-manifests.yaml
kubectl -n boutique rollout status deploy/frontend --timeout=300s
echo "frontend:  kubectl -n boutique port-forward svc/frontend 8080:80"
