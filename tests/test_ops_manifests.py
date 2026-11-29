"""Ops checks for MP229: Kubernetes manifests, CI workflow and Dockerfile.

These tests read only files that are committed to git (no CSVs needed), so
they also run in GitHub Actions. They guard the exact names, ports, replica
count and probe rules from PROBLEM.md section 6 against accidental edits.
"""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(relative_path: str) -> dict:
    return yaml.safe_load((ROOT / relative_path).read_text())


@pytest.fixture(scope="module")
def deployment() -> dict:
    return load_yaml("k8s/deployment.yaml")


@pytest.fixture(scope="module")
def service() -> dict:
    return load_yaml("k8s/service.yaml")


@pytest.fixture(scope="module")
def container(deployment) -> dict:
    return deployment["spec"]["template"]["spec"]["containers"][0]


def test_deployment_name_replicas_and_image(deployment, container):
    assert deployment["kind"] == "Deployment"
    assert deployment["metadata"]["name"] == "mp229-api"
    assert deployment["spec"]["replicas"] == 2
    assert container["image"] == "mp229-api:1.0"
    assert container["ports"][0]["containerPort"] == 8000


def test_deployment_selector_matches_pod_labels(deployment):
    selector = deployment["spec"]["selector"]["matchLabels"]
    pod_labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert selector.items() <= pod_labels.items()


def test_probes_use_health_and_liveness_waits_longer(container):
    readiness = container["readinessProbe"]
    liveness = container["livenessProbe"]
    assert readiness["httpGet"]["path"] == "/health"
    assert liveness["httpGet"]["path"] == "/health"
    assert liveness["initialDelaySeconds"] > readiness["initialDelaySeconds"]


def test_service_name_ports_and_selector(deployment, service):
    assert service["kind"] == "Service"
    assert service["metadata"]["name"] == "mp229-svc"
    port = service["spec"]["ports"][0]
    assert port["port"] == 80
    assert port["targetPort"] == 8000
    pod_labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert service["spec"]["selector"].items() <= pod_labels.items()


def test_ci_workflow_runs_pytest_on_push():
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    # The marking tool needs the literal key "on:", not "true:".
    assert text.lstrip().startswith("on:")
    # YAML 1.1 parses the key `on` as the boolean True.
    triggers = yaml.safe_load(text)[True]
    assert "push" in triggers
    assert "requirements.txt" in text
    assert "pytest" in text


def test_dockerfile_follows_handbook():
    lines = [
        line.strip()
        for line in (ROOT / "Dockerfile").read_text().splitlines()
        if line.strip()
    ]
    assert lines[0] == "FROM python:3.12-slim"
    assert "EXPOSE 8000" in lines
    assert any(
        "uvicorn" in line and "0.0.0.0" in line and "8000" in line
        for line in lines
    )
    # Dependencies are installed before the application code is copied.
    install = next(i for i, line in enumerate(lines) if "pip install" in line)
    copy_app = next(i for i, line in enumerate(lines) if line.startswith("COPY app/"))
    assert install < copy_app
    assert (ROOT / ".dockerignore").is_file()
