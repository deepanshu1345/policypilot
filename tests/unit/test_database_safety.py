"""Ensure destructive test fixtures cannot target the configured application DB."""

import pytest

from tests.conftest import database_url_for_tests


@pytest.mark.parametrize("name", ["policypilot", 'bad"name', "name;drop", "x" * 64])
def test_rejects_unsafe_test_database_names(monkeypatch, name):
    monkeypatch.setenv("TEST_DATABASE_NAME", name)
    with pytest.raises(ValueError):
        database_url_for_tests("postgresql://owner:pass@localhost/policypilot")


def test_app_database_with_test_suffix_still_uses_a_distinct_database(monkeypatch):
    monkeypatch.delenv("TEST_DATABASE_NAME", raising=False)
    result = database_url_for_tests("postgresql://owner:pass@localhost/example_test")
    assert result.endswith("/example_test_test")


def test_valid_explicit_test_database(monkeypatch):
    monkeypatch.setenv("TEST_DATABASE_NAME", "isolated_test")
    assert database_url_for_tests("postgresql://owner:pass@localhost/app").endswith(
        "/isolated_test"
    )


def test_encoded_application_name_cannot_bypass_guard(monkeypatch):
    monkeypatch.setenv("TEST_DATABASE_NAME", "policypilot")
    with pytest.raises(ValueError):
        database_url_for_tests("postgresql://owner:pass@localhost/%70olicypilot")
