"""Unit tests for poster_gateway: choosing the model route and validating its configuration.

No network is used and no real credential: the environment is patched with made-up values.

Run: python -m pytest tests/test_poster_gateway.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import poster_gateway as G  # noqa: E402

# The module holds no host name: it reads the allowed host from POSTER_API_HOST. The tests use an invented one.
HOST = "gateway.example.invalid"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("POSTER_API_ROUTING", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "POSTER_API_KEY_HEADER", "VISION_MODEL", "POSTER_API_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTER_API_HOST", HOST)


class TestConfiguredHost:
    def test_the_host_is_read_from_the_environment(self):
        assert G._allowed_host() == HOST

    def test_it_is_lower_cased_and_a_trailing_dot_is_dropped(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_HOST", "Gateway.Example.Invalid.")
        assert G._allowed_host() == HOST

    def test_not_set_means_no_host(self, monkeypatch):
        monkeypatch.delenv("POSTER_API_HOST")
        assert G._allowed_host() is None

    def test_not_set_is_an_error_that_says_what_to_set_when_it_is_required(self, monkeypatch):
        monkeypatch.delenv("POSTER_API_HOST")
        with pytest.raises(ValueError, match="POSTER_API_HOST"):
            G._allowed_host(required=True)

    @pytest.mark.parametrize("value", ["https://gateway.example.invalid", "gateway.example.invalid:443", "gateway.example.invalid/model", "user@gateway.example.invalid",
                                       "gateway example.invalid", "-gateway.example.invalid", "gateway..example.invalid", "localhost", "192.168.0.1", "1.2.3.4", "a" * 300 + ".invalid", "gateway.example.invalid?x"])
    def test_something_that_is_not_a_plain_host_name_is_refused(self, monkeypatch, value):
        monkeypatch.setenv("POSTER_API_HOST", value)
        with pytest.raises(ValueError):
            G._allowed_host()

    def test_the_module_source_names_no_host(self):
        # the host comes from the environment, so the source must contain no host name of its own (checked by shape, not by naming one)
        import re
        source = Path(G.__file__).read_text(encoding="utf-8")
        hosts = re.findall(r"(?<![\w.@/-])(?:[a-z0-9-]+\.){2,}(?:com|net|org|io|dev|de|eu|cloud)\b", source, flags=re.I)
        real = [h for h in hosts if not h.lower().endswith(("example.org", "example.com", "example.net", ".invalid"))]
        assert real == [], f"host names written in the source: {real}"
        assert "api.example.org" in source        # the only host-shaped text is the documented example in an error message


class TestRouting:
    def test_auto_chooses_the_model_route_only_for_its_host(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}/model")
        assert G.uses_model_route() is True

    def test_auto_leaves_any_other_host_alone(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.example.invalid/v1")
        assert G.uses_model_route() is False

    def test_auto_with_no_url_leaves_it_alone(self):
        assert G.uses_model_route() is False

    def test_auto_never_chooses_the_model_route_when_no_host_is_configured(self, monkeypatch):
        monkeypatch.delenv("POSTER_API_HOST")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}/model")
        assert G.uses_model_route() is False

    def test_a_host_set_in_a_different_case_still_matches(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_HOST", HOST.upper())
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}/model")
        assert G.uses_model_route() is True

    def test_auto_does_not_throw_on_a_url_that_cannot_be_parsed(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://[::1")
        assert G.uses_model_route() is False

    def test_a_host_that_only_looks_like_it_is_not_accepted(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}.attacker.invalid/model")
        assert G.uses_model_route() is False

    def test_a_forced_model_route(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "model")
        assert G.uses_model_route() is True

    def test_a_forced_model_route_still_needs_a_configured_host_to_build_its_url(self, monkeypatch):
        monkeypatch.delenv("POSTER_API_HOST")
        monkeypatch.setenv("POSTER_API_ROUTING", "model")
        with pytest.raises(ValueError, match="POSTER_API_HOST"):
            G._validate_base_url("https://gateway.example.invalid/model")

    def test_a_forced_anthropic_route(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "anthropic")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://{HOST}/model")
        assert G.uses_model_route() is False

    def test_an_unknown_routing_value_is_refused(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_ROUTING", "elsewhere")
        with pytest.raises(ValueError):
            G.uses_model_route()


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
        "https://other.example.invalid/model", "", None, 123, "https://" + HOST + "/" + "a" * 3000,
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


class TestHostEdgeCases:
    def test_a_very_long_host_name_is_refused(self, monkeypatch):
        # five 60-character labels are 304 characters: each label is allowed, the whole name is not
        monkeypatch.setenv("POSTER_API_HOST", ".".join(["a" * 60] * 5))
        with pytest.raises(ValueError):
            G._allowed_host()

    def test_a_long_but_allowed_host_name_is_accepted(self, monkeypatch):
        monkeypatch.setenv("POSTER_API_HOST", ".".join(["a" * 60] * 4))
        assert len(G._allowed_host()) == 243

    @pytest.mark.parametrize("base_url", ["file:///model", "/model", "model", "https:///model", "mailto:someone"])
    def test_a_url_with_no_host_is_not_the_model_route_even_when_no_host_is_configured(self, monkeypatch, base_url):
        # with no configured host the comparison must be skipped altogether, not made against an empty name
        monkeypatch.delenv("POSTER_API_HOST")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", base_url)
        assert G.uses_model_route() is False
