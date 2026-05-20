"""CloakBrowser backend — stealth Chromium via native Python API.

CloakBrowser (https://github.com/CloakHQ/CloakBrowser) is a drop-in Playwright
replacement with 49+ source-level C++ fingerprint patches.  It passes bot
detection (reCAPTCHA v3 0.9, Cloudflare Turnstile, FingerprintJS).

When ``browser.cloakbrowser.enabled`` is ``True`` (default after this
integration), Hermes launches CloakBrowser's Chromium directly and exposes its
CDP endpoint to the existing agent-browser CLI via ``--cdp <url>``.  This means:

* All existing browser_tool behaviour (snapshots, clicks, type, scroll, vision,
  console) works unchanged — agent-browser is the CDP client, CloakBrowser is
  the stealth Chromium server.
* Humanize behaviour is enabled via the ``humanize`` flag so mouse, keyboard
  and scroll actions appear human.

Config (``config.yaml``)::

    browser:
      cloakbrowser:
        enabled: true          # default
        humanize: true         # human-like mouse/keyboard/scroll
        headless: true         # false only when debugging
        proxy: "..."           # optional
        geoip: true            # auto-detect timezone/locale from proxy
        proxy_auth:            # optional, separate from proxy string
          username: "..."
          password: "..."

Env overrides::

    CLOAKBROWSER_ENABLED=1
    CLOAKBROWSER_HUMANIZE=1
    CLOAKBROWSER_HEADLESS=0       # override to headed mode
    CLOAKBROWSER_PROXY=http://...
    CLOAKBROWSER_GEOIP=1
    CLOAKBROWSER_PROXY_USER=...
    CLOAKBROWSER_PROXY_PASS=...
"""

from __future__ import annotations

import logging
import os
import random
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def is_cloakbrowser_enabled() -> bool:
    """Return True when CloakBrowser should be used for local sessions."""
    # Env wins
    env_val = os.getenv("CLOAKBROWSER_ENABLED", "").strip().lower()
    if env_val in {"1", "true", "yes", "on"}:
        return True
    if env_val in {"0", "false", "no", "off"}:
        return False
    # Fallback to config
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        browser_cfg = cfg.get("browser", {})
        if isinstance(browser_cfg, dict):
            cloak_cfg = browser_cfg.get("cloakbrowser", {})
            if isinstance(cloak_cfg, dict):
                return bool(cloak_cfg.get("enabled", False))
    except Exception as exc:
        logger.debug("cloakbrowser config check failed: %s", exc)
    return False


def _cloak_config() -> Dict[str, Any]:
    """Read browser.cloakbrowser config block."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        browser_cfg = cfg.get("browser", {})
        if isinstance(browser_cfg, dict):
            cloak_cfg = browser_cfg.get("cloakbrowser", {})
            if isinstance(cloak_cfg, dict):
                return dict(cloak_cfg)
    except Exception as exc:
        logger.debug("cloakbrowser config read failed: %s", exc)
    return {}


def _cloaksrv_port() -> int:
    """Pick a random ephemeral port (8000-65000) for CloakBrowser CDP."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

_CLOAK_SESSIONS: Dict[str, Dict[str, Any]] = {}
_CLOAK_LOCK = threading.Lock()


def _get_cloak_task_session(task_id: str) -> Optional[Dict[str, Any]]:
    with _CLOAK_LOCK:
        return _CLOAK_SESSIONS.get(task_id)


def _launch_cloakbrowser(task_id: str) -> Dict[str, Any]:
    """Launch CloakBrowser Chromium and return session metadata with CDP URL."""
    global _CLOAK_SESSIONS

    # Lazy imports — graceful degrade if cloakbrowser is not installed
    try:
        from cloakbrowser import launch
    except ImportError as exc:
        raise RuntimeError(
            "cloakbrowser not installed. "
            "Install with:  hermes venv pip install cloakbrowser"
        ) from exc

    cfg = _cloak_config()
    port = _cloaksrv_port()

    args = [f"--remote-debugging-port={port}"]

    # Merge proxy from env or config
    proxy: Optional[str] = None
    proxy_env = os.getenv("CLOAKBROWSER_PROXY", "").strip()
    if proxy_env:
        proxy = proxy_env
    elif cfg.get("proxy"):
        proxy = str(cfg["proxy"])

    # Proxy auth (env overrides config)
    proxy_user = os.getenv("CLOAKBROWSER_PROXY_USER", "").strip()
    proxy_pass = os.getenv("CLOAKBROWSER_PROXY_PASS", "").strip()
    if not proxy_user and cfg.get("proxy_auth"):
        auth = cfg["proxy_auth"]
        if isinstance(auth, dict):
            proxy_user = str(auth.get("username", ""))
            proxy_pass = str(auth.get("password", ""))

    if proxy and proxy_user and proxy_pass:
        # cloakbrowser accepts proxy string or dict; keep it simple
        proxy = proxy.replace("http://", f"http://{proxy_user}:{proxy_pass}@")
        proxy = proxy.replace("socks5://", f"socks5://{proxy_user}:{proxy_pass}@")

    humanize = _env_bool("CLOAKBROWSER_HUMANIZE", cfg.get("humanize", True))
    headless = _env_bool("CLOAKBROWSER_HEADLESS", cfg.get("headless", True))
    geoip = _env_bool("CLOAKBROWSER_GEOIP", cfg.get("geoip", False))

    logger.info(
        "Launching CloakBrowser for task %s (port=%d humanize=%s headless=%s geoip=%s)",
        task_id, port, humanize, headless, geoip,
    )

    launch_kwargs: Dict[str, Any] = {
        "args": args,
        "headless": headless,
        "humanize": humanize,
    }
    if proxy:
        launch_kwargs["proxy"] = proxy
    if geoip:
        launch_kwargs["geoip"] = True

    browser = launch(**launch_kwargs)

    # Create a page for direct Python-side interaction (cookie injection, etc.)
    page = browser.new_page()
    # Navigate to about:blank so the context has a default origin for cookie ops
    page.goto("about:blank")

    cdp_url = f"http://127.0.0.1:{port}"
    session = {
        "browser": browser,
        "page": page,
        "cdp_url": cdp_url,
        "port": port,
        "task_id": task_id,
    }

    with _CLOAK_LOCK:
        _CLOAK_SESSIONS[task_id] = session

    logger.info("CloakBrowser live for task %s → CDP %s", task_id, cdp_url)
    return session


def cloakbrowser_ensure(task_id: str) -> str:
    """Ensure CloakBrowser is running for task_id and return CDP URL.

    Idempotent: returns existing session if already alive.
    """
    existing = _get_cloak_task_session(task_id)
    if existing:
        # Quick health check
        try:
            import requests
            resp = requests.get(f"{existing['cdp_url']}/json/version", timeout=5)
            if resp.status_code == 200:
                logger.debug("Reusing CloakBrowser session %s", task_id)
                return str(existing["cdp_url"])
        except Exception:
            logger.warning("CloakBrowser session %s unhealthy, relaunching", task_id)
            cloakbrowser_close(task_id)
    _launch_cloakbrowser(task_id)
    return str(_CLOAK_SESSIONS[task_id]["cdp_url"])


def cloakbrowser_close(task_id: str) -> bool:
    """Close CloakBrowser for a given task_id.  No-op if not found."""
    with _CLOAK_LOCK:
        session = _CLOAK_SESSIONS.pop(task_id, None)
    if not session:
        return False
    browser = session.get("browser")
    if browser:
        try:
            browser.close()
            logger.info("CloakBrowser closed for task %s", task_id)
        except Exception as exc:
            logger.warning("Error closing CloakBrowser for %s: %s", task_id, exc)
    return True


def cloakbrowser_close_all() -> None:
    """Emergency teardown (atexit / signal handler).  Must not raise."""
    with _CLOAK_LOCK:
        sessions = list(_CLOAK_SESSIONS.items())
        _CLOAK_SESSIONS.clear()
    for task_id, session in sessions:
        browser = session.get("browser")
        if browser:
            try:
                browser.close()
                logger.info("CloakBrowser emergency-close %s", task_id)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Cookie injection helper
# ---------------------------------------------------------------------------

VALID_SAME_SITE = {"strict", "lax", "none"}


def _normalize_samesite(raw: Any) -> Optional[str]:
    """Normalize sameSite values from Chrome cookie exports to Playwright's Strict|Lax|None."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "unspecified", "no_restriction", "no restriction", "-1"):
        return None
    if s in VALID_SAME_SITE:
        return s.capitalize()
    # Already capitalized forms
    cap = str(raw).strip().capitalize()
    if cap in {"Strict", "Lax", "None"}:
        return cap
    return None


def cloakbrowser_inject_cookies(page: Any, cookies: list) -> int:
    """Inject cookies into a CloakBrowser page context.

    Handles normalization of sameSite values (Chrome export formats often
    use lowercase or ``unspecified``; Playwright requires ``Strict|Lax|None``).

    Args:
        page: Playwright Page object (obtained from cloakbrowser_ensure session).
        cookies: List of cookie dicts (e.g. from Chrome / Get cookies.txt LOCALLY).
               Each dict must have ``name``, ``value``, ``domain``.
               Supports ``path``, ``expirationDate``, ``httpOnly``, ``secure``,
               ``sameSite``.
    Returns:
        Number of cookies successfully added.
    """
    ctx = page.context
    valid = []
    for c in cookies:
        cookie = {
            "name": c["name"],
            "value": c["value"],
            "domain": c["domain"],
            "path": c.get("path", "/"),
        }
        # expirationDate in Chrome exports is a float Unix timestamp
        exp = c.get("expirationDate")
        if exp is not None:
            try:
                cookie["expires"] = int(float(exp))
            except (TypeError, ValueError):
                pass
        if c.get("httpOnly"):
            cookie["httpOnly"] = True
        if c.get("secure"):
            cookie["secure"] = True
        same_site = _normalize_samesite(c.get("sameSite"))
        if same_site:
            cookie["sameSite"] = same_site
        valid.append(cookie)
    ctx.add_cookies(valid)
    return len(valid)
