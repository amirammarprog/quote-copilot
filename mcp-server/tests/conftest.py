import os

import pytest

from quote_mcp.db import get_engine
from quote_mcp.seed import seed


@pytest.fixture
def engine():
    """Seeded database. Uses TEST_DATABASE_URL (Postgres in CI) or in-memory SQLite."""
    url = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")
    eng = get_engine(url)
    seed(eng, reset=True)
    yield eng
    eng.dispose()
