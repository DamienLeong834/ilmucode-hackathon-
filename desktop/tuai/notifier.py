"""Family notifications via Telegram.

A bot message with a snapshot reaches every family member's phone instantly
and needs no app-store approval, no monthly fee and no cloud service beyond
Telegram itself. Falls back to a local log entry when unconfigured.
"""
from __future__ import annotations

import logging
from datetime import datetime

import requests

log = logging.getLogger(__name__)

TIMEOUT = 15


def send_message(cfg: dict, text: str) -> bool:
    tg = cfg.get("telegram", {}) or {}
    token, chat_ids = tg.get("bot_token", ""), tg.get("chat_ids", []) or []
    if not token or not chat_ids:
        log.warning("Telegram not configured; alert only logged locally:\n%s", text)
        return False
    ok = True
    for chat_id in chat_ids:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=TIMEOUT,
            )
            if r.status_code != 200:
                ok = False
                log.error("Telegram sendMessage %s -> %s", chat_id, r.text[:200])
        except Exception as exc:
            ok = False
            log.error("Telegram sendMessage %s failed: %s", chat_id, exc)
    return ok


def send_photo(cfg: dict, photo_bytes: bytes, caption: str = "") -> bool:
    tg = cfg.get("telegram", {}) or {}
    token, chat_ids = tg.get("bot_token", ""), tg.get("chat_ids", []) or []
    if not token or not chat_ids:
        log.warning("Telegram not configured; photo alert only logged:\n%s", caption)
        return False
    ok = True
    for chat_id in chat_ids:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendPhoto",
                data={"chat_id": chat_id, "caption": caption[:1000]},
                files={"photo": ("frame.jpg", photo_bytes, "image/jpeg")},
                timeout=TIMEOUT,
            )
            if r.status_code != 200:
                ok = False
                log.error("Telegram sendPhoto %s -> %s", chat_id, r.text[:200])
        except Exception as exc:
            ok = False
            log.error("Telegram sendPhoto %s failed: %s", chat_id, exc)
    return ok


def alert_text(kind: str, detail: str, camera_name: str = "") -> str:
    """Web parity: alerts carry the camera name for multi-camera homes."""
    stamp = datetime.now().strftime("%d %b %Y, %I:%M %p")
    header = {
        "no_reaction": "🚨 NO RESPONSE TO CHECK",
        "resolved": "✅ ALERT CLEARED",
        "test": "🧪 TuAI Watch test message",
    }.get(kind, "ℹ️ TuAI Watch notice")
    prefix = f"[{camera_name}] " if camera_name else ""
    return f"{prefix}{header}\n{stamp}\n\n{detail}"
