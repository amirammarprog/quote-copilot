"""Headless UI test: select a request, run the agent, approve the quote."""

import os
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def seeded_db(tmp_path, monkeypatch):
    from quote_mcp.db import get_engine
    from quote_mcp.seed import seed

    url = f"sqlite:///{(tmp_path / 'ui.db').as_posix()}"
    seed(get_engine(url))
    # The app spawns the MCP server over stdio; it inherits these variables.
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("EXTRACTOR", "rules")
    monkeypatch.delenv("MCP_URL", raising=False)
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("KNOWLEDGE_DATABASE_URL", f"sqlite:///{(tmp_path / 'knowledge.db').as_posix()}")
    assert sys.executable and os.environ["DATABASE_URL"] == url


def test_run_and_approve_first_request():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()  # "Run agent" on the first inbox item
    assert not at.exception
    assert any("awaiting_review" in c.value for c in at.caption)

    approve = next(b for b in at.button if b.label == "Approve and send")
    approve.click().run()
    assert not at.exception
    assert at.success and "Saved Q-" in at.success[0].value
