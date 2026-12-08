"""Unit tests for poster_gateway: choosing the model route and validating its configuration.

No network is used and no real credential: the environment is patched with made-up values.

Run: python -m pytest tests/test_poster_gateway.py -v
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import poster_gateway as G  # noqa: E402

# The module holds no host name: the route talks to the host of ANTHROPIC_BASE_URL. The tests use an invented one.
HOST = "gateway.example.invalid"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("POSTER_API_ROUTING", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "POSTER_API_KEY_HEADER", "VISION_MODEL", "POSTER_API_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)


class TestNoHostInSource:
    def test_the_module_source_names_no_host(self):
        # the host comes from ANTHROPIC_BASE_URL, so the source must contain no host name of its own (checked by shape, not by naming one)
        source = Path(G.__file__).read_text(encoding="utf-8")
        hosts = re.findall(r"(?<![\w.@/-])(?:[a-z0-9-]+\.){2,}(?:com|net|org|io|dev|de|eu|cloud)\b", source, flags=re.I)
        real = [h for h in hosts if not h.lower().endswith(("example.org", "example.com", "example.net", ".invalid"))]
        assert real == [], f"host names written in the source: {real}"

    def test_the_old_host_variable_is_gone(self):
        assert "POSTER_API_HOST" not in Path(G.__file__).read_text(encoding="utf-8")


class TestRouting:
    @pytest.mark.parametrize("base_url", [f"https://{HOST}/model", f"https://{HOST}", "https://api.example.invalid/v1", "", "http://[::1"])
    def test_by_default_the_shared_client_is_used_whatever_the_url_is(self, monkeypatch, base_url):
        # a URL, even one of the right shape, never moves the pipeline to the model route by itself
        monkeypatch.setenv("ANTHROPIC_BASE_URL", base_url)
        assert G.uses_model_route() is False

    def test_no_setting_at_all_uses_the_shared_client(self):
        assert G.uses_model_route() is False

    def test_the_model_route_needs_to_be_asked_for(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "model")
        assert G.uses_model_route() is True

    def test_auto_means_the_shared_client(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "auto")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}/model")
        assert G.uses_model_route() is False

    def test_anthropic_means_the_shared_client(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "anthropic")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}/model")
        assert G.uses_model_route() is False

    @pytest.mark.parametrize("value", ["elsewhere", "MODEL", "Model", "true", "1", " model"])
    def test_an_unknown_routing_value_is_refused(self, monkeypatch, value):
        monkeypatch.setenv("POSTER_API_ROUTING", value)
        with pytest.raises(ValueError):
            G.uses_model_route()

    def test_the_model_route_takes_its_host_from_the_url_it_is_given(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "model")
        assert G._validate_base_url(f"https://{HOST}") == f"https://{HOST}/model"
        assert G._validate_base_url("https://other.example.invalid/model/") == "https://other.example.invalid/model"

    def test_a_missing_url_is_refused_with_a_message_that_says_what_to_set(self):
        with pytest.raises(ValueError, match="ANTHROPIC_BASE_URL"):
            G._validate_base_url("")


class TestBaseUrl:
    @pytest.mark.parametrize("url", [f"https://{HOST}", f"https://{HOST}/", f"https://{HOST}/model", f"https://{HOST}/model/", f"https://{HOST}:443/model", f"https://{HOST.upper()}/model"])
    def test_accepted_forms_are_normalised(self, url):
        assert G._validate_base_url(url) == f"https://{HOST}/model"

    @pytest.mark.parametrize("url", [
        f"http://{HOST}/model",                       # not https
        f"https://{HOST}:8443/model",                 # another port
        f"https://user:pass@{HOST}/model",            # credentials in the url
        f"https://{HOST}/model?x=1",                  # query
        f"https://{HOST}/model#frag",                 # fragment
        f"https://{HOST}/other",                      # another path
        f"https://{HOST}/model/../x",                 # path trick
        f"https://{HOST}/mod%65l",                    # percent-encoding
        f"https://{HOST}\\model",                     # backslash
        f"https://{HOST}/model with space",           # whitespace
        "", None, 123, "https://" + HOST + "/" + "a" * 3000,
    ])
    def test_refused_forms(self, url):
        with pytest.raises(ValueError):
            G._validate_base_url(url)


    # The validator filters raw characters first and then checks the parsed parts. Some inputs are refused by both, so
    # these pin down the ones that only one of the two refuses.
    def test_a_tab_is_refused_by_the_character_filter_alone(self):
        with pytest.raises(ValueError):
            G._validate_base_url(f"https://{HOST}/model\t")

    @pytest.mark.parametrize("url", [f"https://{HOST}:8443/model", f"https://user:pass@{HOST}/model", f"https://{HOST}/other", f"https://{HOST}/model/extra"])
    def test_a_port_credentials_or_path_are_refused_by_the_parsed_checks_alone(self, url):
        with pytest.raises(ValueError):
            G._validate_base_url(url)


class TestModelName:
    @pytest.mark.parametrize("name", ["model-a", "model.b:2", "A1", "x" * 256])
    def test_safe_names(self, name):
        assert G._validate_model(name) == name

    @pytest.mark.parametrize("name", ["", None, "../x", "a/b", "a..b", " a", "a b", "-a", "x" * 257, "a?b", "a#b", 5])
    def test_unsafe_names(self, name):
        with pytest.raises(ValueError):
            G._validate_model(name)


class TestHeaderName:
    def test_a_custom_header_is_lower_cased(self):
        assert G._validate_header("X-Custom-Key") == "x-custom-key"

    @pytest.mark.parametrize("name", ["Authorization", "authorization", "Host", "Content-Type", "Cookie", "User-Agent", "anthropic-version", "X-Api Key", "", "a" * 129, None, "bad:name"])
    def test_reserved_or_malformed_names_are_refused(self, name):
        with pytest.raises(ValueError):
            G._validate_header(name)


class TestApiKey:
    def test_a_printable_key_is_accepted(self):
        assert G._validate_api_key("test-key-123") == "test-key-123"

    @pytest.mark.parametrize("key", ["", None, "has space", "tab\tin", "new\nline", "café", "x" * 4097])
    def test_other_keys_are_refused(self, key):
        with pytest.raises(ValueError):
            G._validate_api_key(key)

    def test_the_key_is_not_shown_in_the_configuration_repr(self):
        config = G._Configuration(f"https://{HOST}/model", "secret-value-123", "x-api-key", "model-a")
        assert "secret-value-123" not in repr(config)


class TestTimeout:
    @pytest.mark.parametrize("value, expected", [("300", 300.0), (45, 45.0), (0.5, 0.5), ("600", 600.0)])
    def test_valid_values(self, value, expected):
        assert G._validate_timeout(value) == expected

    @pytest.mark.parametrize("value", [0, -1, "0", "601", "nan", "inf", "-inf", "abc", "", None, True, [], 601])
    def test_invalid_values(self, value):
        with pytest.raises(ValueError):
            G._validate_timeout(value)


class TestConfigurationFromEnvironment:
    def set_all(self, monkeypatch, **overrides):
        values = {"ANTHROPIC_BASE_URL": f"https://{HOST}", "ANTHROPIC_API_KEY": "test-key", "VISION_MODEL": "model-a"}
        values.update(overrides)
        for k, v in values.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)

    def test_a_full_configuration(self, monkeypatch):
        self.set_all(monkeypatch, POSTER_API_KEY_HEADER="X-Route-Key", POSTER_API_TIMEOUT_SECONDS="120")
        config = G._configuration_from_environment()
        assert config.base_url == f"https://{HOST}/model" and config.api_key == "test-key"
        assert config.api_key_header == "x-route-key" and config.model == "model-a" and config.timeout_seconds == 120.0

    def test_defaults(self, monkeypatch):
        self.set_all(monkeypatch)
        config = G._configuration_from_environment()
        assert config.api_key_header == "x-api-key" and config.timeout_seconds == 300.0

    @pytest.mark.parametrize("missing", ["ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "VISION_MODEL"])
    def test_each_required_setting_is_required(self, monkeypatch, missing):
        self.set_all(monkeypatch, **{missing: None})
        with pytest.raises(ValueError):
            G._configuration_from_environment()

    def test_a_bad_value_is_reported_up_front(self, monkeypatch):
        self.set_all(monkeypatch, POSTER_API_TIMEOUT_SECONDS="9999")
        with pytest.raises(ValueError):
            G._configuration_from_environment()


class TestHostOfTheUrl:
    @pytest.mark.parametrize("url", [
        "https://localhost/model", "https://192.168.0.1/model", "https://1.2.3.4", "https://[::1]/model",      # no single-label names, no IP addresses
        "https://-gateway.example.invalid/model", "https://gateway..example.invalid/model", "https://gateway_name.example.invalid/model",
        "https://" + ".".join(["a" * 60] * 5) + "/model",                                                      # the whole name is too long
    ])
    def test_a_host_that_is_not_a_plain_dns_name_is_refused(self, url):
        with pytest.raises(ValueError):
            G._validate_base_url(url)

    def test_a_long_but_allowed_host_name_is_accepted(self):
        host = ".".join(["a" * 60] * 4)
        assert G._validate_base_url(f"https://{host}/model") == f"https://{host}/model"

    def test_the_host_is_lower_cased(self):
        assert G._validate_base_url("https://Gateway.Example.Invalid/Model".replace("/Model", "/model")) == f"https://{HOST}/model"

    @pytest.mark.parametrize("url", [f"https://{HOST}.", "https://gateway.example.invalid.:443/model"])
    def test_a_trailing_dot_is_not_accepted(self, url):
        with pytest.raises(ValueError):
            G._validate_base_url(url)

    @pytest.mark.parametrize("url", [f"https://{HOST}@other.example.invalid/model", f"https://other.example.invalid@{HOST}/model"])
    def test_a_host_hidden_behind_credentials_is_refused(self, url):
        with pytest.raises(ValueError):
            G._validate_base_url(url)
