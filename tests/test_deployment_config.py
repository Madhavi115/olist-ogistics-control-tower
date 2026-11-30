"""Unit tests for local Phase 6 configuration tooling (no Docker required)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_url_patch_inserts_env_default():
    module = load("configure_dashboard_urls", "scripts/configure_dashboard_urls.py")
    text = 'from __future__ import annotations\n\nimport streamlit as st\nx = st.text_input("API", "http://127.0.0.1:8000")\n'
    updated, changed = module.patch_source(text)
    assert changed
    assert 'import os\n' in updated
    assert 'os.environ.get("OLIST_API_URL", "http://127.0.0.1:8000")' in updated


def test_url_patch_idempotent():
    module = load("configure_dashboard_urls", "scripts/configure_dashboard_urls.py")
    text = 'from __future__ import annotations\nx = "http://127.0.0.1:8000"\n'
    first, _ = module.patch_source(text)
    second, changed = module.patch_source(first)
    assert not changed
    assert first == second


def test_url_patch_fails_closed():
    module = load("configure_dashboard_urls", "scripts/configure_dashboard_urls.py")
    try:
        module.patch_source('from __future__ import annotations\nx = "http://other"\n')
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown dashboard layout should not be modified")


def test_service_checker_success():
    module = load("check_services", "scripts/check_services.py")
    from io import BytesIO

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return BytesIO(b"ok")

    with patch.object(module, "urlopen", return_value=Response()):
        assert module.check_endpoint("http://localhost/health")["ok"]


def test_service_checker_failure():
    module = load("check_services", "scripts/check_services.py")
    from urllib.error import URLError

    with patch.object(module, "urlopen", side_effect=URLError("offline")):
        result = module.check_endpoint("http://localhost/health")
        assert result["ok"] is False
        assert result["error"] == "URLError"
