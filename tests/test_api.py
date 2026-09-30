from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "GreenCloudOps API"
    assert data["data_mode"] == "experiment"


def test_cluster_endpoint():
    response = client.get("/api/cluster")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_context_endpoint():
    response = client.get("/api/context")

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["total_observations"], int)
    assert isinstance(data["contexts"], dict)
    assert isinstance(data["latest"], dict)


def test_recommendation_endpoint():
    response = client.get("/api/recommendation")

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["total_recommendations"], int)
    assert isinstance(data["latest"], dict)
    assert isinstance(data["candidate_distribution"], dict)
    assert isinstance(data["mean_selected_cpu_m"], (int, float))
    assert isinstance(data["mean_ca_spts_score"], (int, float))


def test_comparison_endpoint():
    response = client.get("/api/comparison")

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["matched_observations"], int)
    assert isinstance(data["same_candidate"], int)
    assert isinstance(data["different_candidate"], int)
    assert isinstance(data["change_rate_pct"], (int, float))
    assert isinstance(data["mean_static_cpu_m"], (int, float))
    assert isinstance(data["mean_ca_cpu_m"], (int, float))
    assert isinstance(data["mean_cpu_difference_m"], (int, float))


def test_prediction_endpoint():
    response = client.get("/api/prediction")

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["total_predictions"], int)
    assert isinstance(data["latest"], dict)


def test_shap_endpoint():
    response = client.get("/api/explainability/shap")

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["data"], list)


def test_dice_endpoint():
    response = client.get("/api/explainability/dice")

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["data"], list)


def test_dashboard_endpoint():
    response = client.get("/dashboard/")

    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
