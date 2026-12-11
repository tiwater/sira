"""Optional SIRA web operations, governance, and spatial perception console (`sira_console`).

Strictly one-way dependency on `sira` public APIs (enforced by `make check-arch`).
Core `sira` modules never import `sira.ui` or `sira_console`.
"""
from __future__ import annotations

from .server import SiraUIApp, create_ui_server

__all__ = ["SiraUIApp", "create_ui_server"]
