"""HMAC-SHA256 fingerprints of removed values, keyed by a per-install random salt."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

SALT_FILENAME = "salt"
SALT_BYTES = 32


def config_dir() -> Path:
    """User config dir: ``$SWITCHBOARD_CONFIG_DIR``, else ``$XDG_CONFIG_HOME/switchboard``,
    else ``~/.config/switchboard``."""
    if env := os.environ.get("SWITCHBOARD_CONFIG_DIR"):
        return Path(env)
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "switchboard"


def load_salt(directory: Path | None = None) -> bytes:
    """Read the install salt, creating it (mode 0600) on first use."""
    path = (directory or config_dir()) / SALT_FILENAME
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_bytes(SALT_BYTES)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(salt)
    return salt


def value_hash(value: str, salt: bytes) -> str:
    """Hex HMAC-SHA256 of ``value``. Safe to store in audit logs; the value is not."""
    return hmac.new(salt, value.encode("utf-8"), hashlib.sha256).hexdigest()
