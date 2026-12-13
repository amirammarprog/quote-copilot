"""Read a local .env file into os.environ (values already set in the environment win).

Kept tiny on purpose: KEY=VALUE lines, optional quotes, # comments. Values are never logged.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Returns the names (not values) of the variables it set."""
    p = Path(path)
    if not p.is_file():
        return []
    set_names = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value
            set_names.append(key)
    return set_names
