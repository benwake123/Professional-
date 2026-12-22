"""Instagram Graph API client (official API only; no browser automation).

Works with both "Instagram Login" (graph.instagram.com) and "Facebook Login"
(graph.facebook.com): the content-publishing endpoints share the same shape."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from hh.config import Settings

log = logging.getLogger(__name__)
TRANSIENT_CODES = {1, 2, 4, 17, 32, 341, 613}  # unknown/temporary/rate-limit style errors


class GraphError(Exception):
    def __init__(self, status: int, code: int | None, subcode: int | None, message: str):
        super().__init__(f"Graph API {status} code={code} sub={subcode}: {message}")
        self.status, self.code, self.subcode, self.message = status, code, subcode, message

    @property
    def transient(self) -> bool:
        return self.status >= 500 or self.status == 429 or self.code in TRANSIENT_CODES

    @property
    def token_problem(self) -> bool:
        return self.code == 190 or self.status == 401


@dataclass
class ContainerStatus:
    code: str  # IN_PROGRESS | FINISHED | ERROR | EXPIRED | PUBLISHED
    detail: str | None = None


class InstagramClient:
    def __init__(self, st: Settings, token: str | None = None, http: httpx.Client | None = None):
        self.st = st
        self.token = token or st.instagram_access_token
        self.user_id = st.instagram_user_id
        host = "graph.facebook.com" if st.instagram_login_mode == "facebook" else "graph.instagram.com"
        self.base = f"https://{host}/{st.meta_graph_version}"
        self.http = http or httpx.Client(timeout=60)

    def _call(self, method: str, path: str, **params) -> dict:
        params["access_token"] = self.token
        try:
            if method == "GET":
                r = self.http.get(f"{self.base}/{path}", params=params)
            else:
                r = self.http.post(f"{self.base}/{path}", data=params)
        except httpx.TransportError as e:  # timeouts, connection resets: outcome unknown
            raise GraphError(599, None, None, f"network error: {e}") from e
        if r.status_code >= 400:
            try:
                err = r.json().get("error", {})
            except ValueError:
                err = {}
            raise GraphError(r.status_code, err.get("code"), err.get("error_subcode"), err.get("message", r.text[:200]))
        return r.json()

    # ---- creation ---------------------------------------------------------
    def create_image(self, url: str, caption: str, carousel_item: bool = False) -> str:
        p = {"image_url": url}
        if carousel_item:
            p["is_carousel_item"] = "true"
        else:
            p["caption"] = caption
        return self._call("POST", f"{self.user_id}/media", **p)["id"]

    def create_reel(self, url: str, caption: str, share_to_feed: bool = True) -> str:
        return self._call("POST", f"{self.user_id}/media", media_type="REELS", video_url=url, caption=caption,
                          share_to_feed=str(share_to_feed).lower())["id"]

    def create_video_item(self, url: str) -> str:
        return self._call("POST", f"{self.user_id}/media", media_type="VIDEO", video_url=url, is_carousel_item="true")["id"]

    def create_carousel(self, children: list[str], caption: str) -> str:
        return self._call("POST", f"{self.user_id}/media", media_type="CAROUSEL", children=",".join(children), caption=caption)["id"]

    # ---- state ------------------------------------------------------------
    def container_status(self, container_id: str) -> ContainerStatus:
        d = self._call("GET", container_id, fields="status_code,status")
        return ContainerStatus(d.get("status_code", "IN_PROGRESS"), d.get("status"))

    def publish(self, container_id: str) -> str:
        return self._call("POST", f"{self.user_id}/media_publish", creation_id=container_id)["id"]

    def permalink(self, media_id: str) -> str | None:
        try:
            return self._call("GET", media_id, fields="permalink").get("permalink")
        except GraphError:
            return None

    def recent_media(self, limit: int = 10) -> list[dict]:
        return self._call("GET", f"{self.user_id}/media", fields="id,caption,permalink,timestamp", limit=limit).get("data", [])

    # ---- tokens -----------------------------------------------------------
    def refresh_long_lived_token(self) -> tuple[str, int]:
        """Instagram Login long-lived tokens last 60 days and can be refreshed."""
        r = self.http.get("https://graph.instagram.com/refresh_access_token",
                          params={"grant_type": "ig_refresh_token", "access_token": self.token})
        if r.status_code >= 400:
            raise GraphError(r.status_code, None, None, r.text[:200])
        d = r.json()
        return d["access_token"], int(d.get("expires_in", 0))

    # ---- comments / messaging (used from Week 6 on) -------------------------
    def reply_to_comment(self, comment_id: str, text: str) -> str:
        return self._call("POST", f"{comment_id}/replies", message=text)["id"]

    # ---- direct messages (optional module) ------------------------------------
    def send_dm(self, recipient_id: str, text: str) -> str | None:
        """Reply to a user who messaged us. Meta only allows this inside the response window."""
        who = self.st.facebook_page_id if self.st.instagram_login_mode == "facebook" else self.user_id
        try:
            r = self.http.post(f"{self.base}/{who}/messages", params={"access_token": self.token},
                               json={"recipient": {"id": recipient_id}, "message": {"text": text}})
        except httpx.TransportError as e:
            raise GraphError(599, None, None, f"network error: {e}") from e
        if r.status_code >= 400:
            err = (r.json().get("error", {}) if r.headers.get("content-type", "").startswith("application/json") else {})
            raise GraphError(r.status_code, err.get("code"), err.get("error_subcode"), err.get("message", r.text[:200]))
        return r.json().get("message_id")

    # ---- webhook subscription -----------------------------------------------------
    def subscribe_webhooks(self, fields: list[str]) -> bool:
        """POST /<IG_ID>/subscribed_apps?subscribed_fields=comments,messages"""
        who = self.st.facebook_page_id if self.st.instagram_login_mode == "facebook" else self.user_id
        return bool(self._call("POST", f"{who}/subscribed_apps", subscribed_fields=",".join(fields)).get("success", True))
