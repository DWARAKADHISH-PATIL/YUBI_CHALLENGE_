"""Static offline, asset-pinning, and JS-size checks for the trading-desk UI."""

from __future__ import annotations

import json
import re
from pathlib import Path

_UI_DIR = Path(__file__).resolve().parents[1] / "ui"


def test_ui_js_under_40kb() -> None:
    """Verify custom UI JavaScript stays strictly under 40 KB (40,960 bytes)."""
    app_js = _UI_DIR / "app.js"
    assert app_js.exists()
    assert app_js.stat().st_size < 40 * 1024


def test_ui_zero_external_cdns_and_vendored_pins() -> None:
    """Verify UI files contain zero external http/https URLs and vendor versions are pinned."""
    for path in (_UI_DIR / "index.html", _UI_DIR / "styles.css", _UI_DIR / "app.js"):
        text = path.read_text(encoding="utf-8")
        urls = re.findall(r"https?://[^\s'\"<>)]+", text)
        assert not urls, f"External URL found in {path.name}: {urls}"

    versions = json.loads((_UI_DIR / "vendor" / "VERSIONS.json").read_text(encoding="utf-8"))
    for pkg in ("uplot", "axe-core", "@fontsource/ibm-plex-sans", "@fontsource/ibm-plex-mono"):
        assert pkg in versions and versions[pkg]
    assert (_UI_DIR / "vendor" / "uplot" / "uPlot.iife.min.js").exists()
    assert (_UI_DIR / "vendor" / "uplot" / "uPlot.min.css").exists()
    assert (_UI_DIR / "vendor" / "fonts" / "fonts.css").exists()
