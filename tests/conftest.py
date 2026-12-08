"""Shared test setup.

The pipelines read their model name through `auth.LazyModel`, which asks the model endpoint for its list of models the first time it is read
unless the VISION_MODEL environment variable is set. A unit test must never reach the network, so the variable is set for every test: the
name is only a label here, because the model itself is always replaced by a fake client.
"""
import pytest


@pytest.fixture(autouse=True)
def fixed_model_name(monkeypatch):
    monkeypatch.setenv("VISION_MODEL", "test-model")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
