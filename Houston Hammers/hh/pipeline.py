"""Assemble a post: verified facts -> caption -> rendered media -> draft -> SMS to approvers."""
from __future__ import annotations

import logging
import tempfile
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from hh import approvals, jobs, scheduler
from hh.ai import get_ai_client, polish_caption
from hh.audit import audit
from hh.config import Settings, get_settings, get_tuning
from hh.models import Draft, Game, Player, SourceAsset, Sponsor
from hh.render.brand import BrandKit, load_brand, load_kit
from hh.render.graphics import render_card, render_reel_overlay
from hh.render.video import render_reel
from hh.sms import deliver, get_sender
from hh.storage import Storage, get_storage
from hh.templates import TEMPLATES, Post, build_post
from hh.util import utcnow

log = logging.getLogger(__name__)


class PipelineError(ValueError):
    pass


def _lookup(s: Session, model, ident, label: str):
    if ident is None:
        return None
    obj = s.get(model, int(ident)) if str(ident).isdigit() else s.scalar(select(model).where(model.name == ident))
    if obj is None:
        raise PipelineError(f"{label} {ident!r} not found")
    return obj


def _caption(s: Session, st: Settings, post: Post, brand) -> str:
    return polish_caption(s, get_ai_client(st), post.caption, post.must_include, brand.tone, get_tuning().approval.max_caption_chars)


def _store(storage: Storage, local: Path, ext: str, ctype: str) -> str:
    key = f"renders/{uuid.uuid4().hex}{ext}"
    storage.put_file(key, local, ctype)
    return key


def make_graphic_draft(s: Session, st: Settings, storage: Storage, template: str, *, game: str | int | None = None,
                       player: str | int | None = None, sponsor: str | int | None = None, title: str = "", subtitle: str = "",
                       asset_id: int | None = None, kit: BrandKit | None = None) -> Draft:
    if template not in TEMPLATES or TEMPLATES[template][0] != "graphic":
        raise PipelineError(f"{template!r} is not a graphic template")
    kit = kit or load_kit(s, storage, st)
    g = _lookup(s, Game, game, "game") if game not in (None, "next") else None
    if game == "next":
        from hh.knowledge import next_game

        g = next_game(s)
        if g is None:
            raise PipelineError("no upcoming game in the schedule")
    p, sp = _lookup(s, Player, player, "player"), _lookup(s, Sponsor, sponsor, "sponsor")
    need = TEMPLATES[template][1]
    if (need == "game" and not g) or (need == "player" and not p) or (need == "sponsor" and not sp):
        raise PipelineError(f"template {template} needs a {need}")
    try:
        post = build_post(template, kit.config, game=g, player=p, sponsor=sp, title=title, subtitle=subtitle)
    except ValueError as e:
        raise PipelineError(str(e)) from e
    background = None
    with tempfile.TemporaryDirectory() as td:
        if asset_id:
            a = s.get(SourceAsset, asset_id)
            if not a or a.kind != "image" or not a.storage_key:
                raise PipelineError("background asset must be a stored image")
            if a.rights_status != "cleared":
                raise PipelineError("background photo rights are not cleared")
            background = storage.fetch(a.storage_key, Path(td) / "bg.jpg")
        out = render_card(kit, background=background, out=Path(td) / "card.jpg", **post.card)
        key = _store(storage, out, ".jpg", "image/jpeg")
    d = approvals.create_draft(s, caption=_caption(s, st, post, kit.config), media_key=key, media_type="image",
                               template=template, asset_id=asset_id,
                               features={"game_key": g.key if g else None})
    return d


def make_reel_draft(s: Session, st: Settings, storage: Storage, asset_id: int, start: float, end: float, *,
                    template: str = "match_highlight", title: str = "", game: str | int | None = None,
                    players: list[str] | None = None, fit: str = "crop", focus_x: float = 0.5,
                    sponsor: str | int | None = None, kit: BrandKit | None = None, score: float | None = None,
                    candidate_id: int | None = None) -> tuple[Draft, list[str]]:
    a = s.get(SourceAsset, asset_id)
    if not a or a.kind != "video" or not a.storage_key or a.status not in ("stored", "ready"):
        raise PipelineError("asset must be a stored video")
    if a.rights_status != "cleared":
        raise PipelineError(f"footage rights are '{a.rights_status}'; clear them first (python -m hh asset-rights {a.id} cleared)")
    kit = kit or load_kit(s, storage, st)
    g = _lookup(s, Game, game, "game")
    sp = _lookup(s, Sponsor, sponsor, "sponsor")
    if sp:
        template = "sponsor_spotlight"
    post = build_post(template, kit.config, game=g, sponsor=sp, title=title, players=players or a.players or [],
                      opponent=a.opponent)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = storage.fetch(a.storage_key, td / f"src{Path(a.storage_key).suffix}")
        overlay = render_reel_overlay(kit, headline=post.overlay_headline, sponsor_text=post.sponsor_text, out=td / "overlay.png")
        out, warnings = render_reel(src, overlay, td / "reel.mp4", start, end, fit=fit, focus_x=focus_x)
        key = _store(storage, out, ".mp4", "video/mp4")
    d = approvals.create_draft(s, caption=_caption(s, st, post, kit.config), media_key=key, media_type="reel",
                               template=template, asset_id=asset_id, score=score,
                               features={"start": start, "end": end, "fit": fit, "warnings": warnings, "candidate_id": candidate_id})
    if candidate_id:
        from hh.models import Candidate

        cand = s.get(Candidate, candidate_id)
        if cand:
            cand.status, cand.draft_id = "drafted", d.id
    return d, warnings


def submit(s: Session, st: Settings, d: Draft) -> int:
    res = approvals.submit_for_approval(s, d, st)
    sender = get_sender(st)
    for o in res.outbound:
        deliver(s, sender, o.to, o.body, o.related)
    return len(res.outbound)


# ------------------------------------------------------------------ jobs
@jobs.register("make_graphic")
def _job_graphic(p: dict) -> None:
    from hh import db

    st = get_settings()
    with db.session_scope() as s:
        d = make_graphic_draft(s, st, get_storage(st), p["template"], game=p.get("game"), player=p.get("player"),
                               sponsor=p.get("sponsor"), title=p.get("title", ""), subtitle=p.get("subtitle", ""),
                               asset_id=p.get("asset_id"))
        submit(s, st, d)


@jobs.register("make_reel")
def _job_reel(p: dict) -> None:
    from hh import db

    st = get_settings()
    with db.session_scope() as s:
        d, _ = make_reel_draft(s, st, get_storage(st), p["asset_id"], p["start"], p["end"], template=p.get("template", "match_highlight"),
                               title=p.get("title", ""), game=p.get("game"), players=p.get("players"), fit=p.get("fit", "crop"),
                               focus_x=p.get("focus_x", 0.5), sponsor=p.get("sponsor"), score=p.get("score"),
                               candidate_id=p.get("candidate_id"))
        submit(s, st, d)


# ------------------------------------------------------------------ automatic drafts (opt-in)
@scheduler.task
def auto_drafts() -> None:
    from datetime import timedelta

    from hh import db

    t = get_tuning().auto_drafts
    if not (t.game_day or t.match_result):
        return
    now = utcnow()
    with db.session_scope() as s:
        for g in s.scalars(select(Game).where(Game.active)):
            if t.game_day and now <= g.starts_at <= now + timedelta(hours=t.game_day_hours_before):
                jobs.enqueue(s, "make_graphic", {"template": "game_day", "game": g.id}, dedupe_key=f"auto:game_day:{g.key}")
            if t.match_result and g.result and now - timedelta(hours=48) <= g.starts_at <= now:
                jobs.enqueue(s, "make_graphic", {"template": "match_result", "game": g.id}, dedupe_key=f"auto:match_result:{g.key}")
