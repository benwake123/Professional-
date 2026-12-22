"""Twilio SMS: sending, signature validation, and a test double.

Implemented with plain HTTPS so no SDK is required."""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
from typing import Protocol

import httpx
from sqlalchemy.orm import Session

from hh.config import Settings, get_settings
from hh.models import SmsMessage

log = logging.getLogger(__name__)


class Sender(Protocol):
    def send(self, to: str, body: str) -> str | None: ...


class TwilioSender:
    def __init__(self, s: Settings, client: httpx.Client | None = None):
        self.s = s
        self.client = client or httpx.Client(timeout=20)

    def send(self, to: str, body: str) -> str | None:
        r = self.client.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{self.s.twilio_account_sid}/Messages.json",
            auth=(self.s.twilio_account_sid, self.s.twilio_auth_token),
            data={"To": to, "From": self.s.twilio_from_number, "Body": body},
        )
        r.raise_for_status()
        return r.json().get("sid")


class LogSender:
    """Used when Twilio is not configured yet: messages are only logged."""

    def send(self, to: str, body: str) -> str | None:
        log.warning("SMS not sent (Twilio not configured) to %s: %s", to, body)
        return None


_override: Sender | None = None


def set_sender(sender: Sender | None) -> None:
    global _override
    _override = sender


def get_sender(s: Settings | None = None) -> Sender:
    if _override is not None:
        return _override
    s = s or get_settings()
    return LogSender() if s.missing("twilio") else TwilioSender(s)


def twilio_signature(url: str, params: dict[str, str], auth_token: str) -> str:
    data = url + "".join(f"{k}{params[k]}" for k in sorted(params))
    return base64.b64encode(hmac.new(auth_token.encode(), data.encode(), hashlib.sha1).digest()).decode()


def valid_twilio_signature(url: str, params: dict[str, str], signature: str | None, auth_token: str) -> bool:
    if not signature:
        return False
    return hmac.compare_digest(twilio_signature(url, params, auth_token), signature)


def deliver(s: Session, sender: Sender, to: str, body: str, related: str | None = None) -> None:
    """Send and log one SMS. A failed send is logged, never raised, so one bad
    number cannot block the state machine."""
    sid = None
    try:
        sid = sender.send(to, body)
    except Exception:  # noqa: BLE001
        log.exception("SMS send to %s failed", to)
    s.add(SmsMessage(direction="out", phone=to, body=body, twilio_sid=sid, related=related))
    s.flush()
