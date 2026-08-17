"""Shared pytest fixtures.

Loads a local .env if python-dotenv is present so integration tests can pick up
DATABASE_URL without exporting it by hand.
"""

import os

import pytest

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is a dev-only convenience
    pass


@pytest.fixture
def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set; skipping Postgres integration test")
    return url
