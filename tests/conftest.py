import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from crypto_backtester.db import get_connection


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """Provide a temporary SQLite connection."""
    connection = get_connection(tmp_path / "test.db")
    yield connection
    connection.close()
