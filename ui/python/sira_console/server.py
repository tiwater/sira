"""Public facade for the modular SIRA UI v2 pure-stdlib HTTP server (`sira_console.server`)."""
from __future__ import annotations

from .app import SiraUIApp
from .handlers.evaluation_api import load_m1_archive_summary as _load_m1_archive_summary
from .http_server import UIResponse, create_ui_server, ui_get, ui_post

__all__ = [
    "SiraUIApp",
    "UIResponse",
    "create_ui_server",
    "ui_get",
    "ui_post",
    "_load_m1_archive_summary",
]
