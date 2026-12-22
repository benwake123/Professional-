import subprocess
from datetime import datetime
from pathlib import Path

import httpx
import pytest
from PIL import Image
from sqlalchemy import select

from hh import ai, approvals, jobs, pipeline
from hh.ai import AiClient, BudgetExceeded, month_spend, polish_caption, validate_caption
from hh.config import RenderTuning, Settings
from hh.models import AiUsage, Draft, Game, Player, SourceAsset, Sponsor
from hh.pipeline import PipelineError, make_graphic_draft, make_reel_draft
from hh.render.brand import BrandConfig, BrandKit
from hh.render.graphics import FEED_SIZE, REEL_SIZE, render_card, render_reel_overlay
from hh.render.video import VideoInfo, build_command, build_filter, ffmpeg_exe, plan_clip, probe, RenderError
from hh.storage import LocalStorage
from hh.templates import build_post, hashtags

KIT = BrandKit(config=BrandConfig(template_hashtags={"game_day": ["#GameDay"]}))
GAME = Game(key="k", starts_at=datetime(2026, 5, 2, 0, 30), timezone="America/Chicago", opponent="Dallas",
            venue="Toyota Center", ticket_url="https://t.example/1", active=True)


def test_hashtags_dedupe_and_prefix():
    b = BrandConfig(default_hashtags=["#HoustonHammers", "hammers"], template_hashtags={"x": ["#hammers", "New"]})
    assert hashtags(b, "x") == "#HoustonHammers #hammers #New"


def test_game_day_post_uses_local_time_and_facts():
    p = build_post("game_day", KIT.config, game=GAME)
    assert "Dallas" in p.caption and "Friday, May 1" in p.caption and "7:30 PM CDT" in p.caption
    assert "https://t.example/1" in p.caption and "#GameDay" in p.caption
    assert p.must_include == ["Dallas", "https://t.example/1"]


def test_sponsor_post_always_has_disclosure():
    sp = Sponsor(name="Acme", instagram_handle="acme")
    p = build_post("sponsor_spotlight", KIT.config, sponsor=sp, title="Season kickoff")
    assert "#ad" in p.caption and "@acme" in p.caption and "Acme" in p.must_include


def test_result_needs_result_and_ticket_needs_url():
    with pytest.raises(ValueError):
        build_post("match_result", KIT.config, game=GAME)
    with pytest.raises(ValueError):
        build_post("ticket_promo", KIT.config, game=Game(key="z", starts_at=datetime(2026, 1, 1), timezone="UTC", opponent="X"))


def test_caption_template_override():
    b = BrandConfig(caption_templates={"game_day": "Tonight vs {opponent}! {tags}"})
    assert build_post("game_day", b, game=GAME).caption.startswith("Tonight vs Dallas!")


def test_render_card_and_overlay(tmp_path):
    out = render_card(KIT, kicker="Game day", headline="Houston Hammers vs Dallas", subhead="Friday", lines=["Toyota Center"],
                      badge="Paid partnership", out=tmp_path / "c.jpg")
    im = Image.open(out)
    assert im.size == FEED_SIZE and im.format == "JPEG"
    ov = Image.open(render_reel_overlay(KIT, headline="Rally of the night", sponsor_text="Paid partnership with Acme", out=tmp_path / "o.png"))
    assert ov.size == REEL_SIZE and ov.mode == "RGBA" and ov.getbbox() is not None


def test_render_card_with_photo_background_and_long_text(tmp_path):
    bg = tmp_path / "bg.jpg"
    Image.new("RGB", (1600, 900), (10, 120, 60)).save(bg)
    render_card(KIT, kicker="k", headline="A very long headline " * 8, subhead="s " * 80, background=bg, out=tmp_path / "c.jpg")
    assert Image.open(tmp_path / "c.jpg").size == FEED_SIZE


T = RenderTuning()


def test_plan_clip_rules():
    info = VideoInfo(1920, 1080, 100.0, True)
    s, d, w = plan_clip(info, 10, 30, T)
    assert (s, d) == (9.0, 22.0) and w == []
    s, d, w = plan_clip(info, 0.2, 5, T)
    assert s == 0 and w                                  # short clip warns
    with pytest.raises(RenderError):
        plan_clip(info, 10, 5, T)
    with pytest.raises(RenderError):
        plan_clip(info, 0, 90, T)


def test_filter_graph_variants():
    land = VideoInfo(1920, 1080, 30, True)
    assert "crop='ih*1080/1920'" in build_filter(land, "crop", 0.5, T, 20)
    assert "boxblur" in build_filter(land, "letterbox", 0.5, T, 20)
    port = VideoInfo(1080, 1920, 30, False)
    assert "increase" in build_filter(port, "crop", 0.5, T, 20)
    cmd = build_command("ffmpeg", Path("a.mp4"), Path("o.png"), Path("out.mp4"), port, 1, 20, t=T)
    assert "-an" in cmd and "libx264" in cmd and "+faststart" in cmd
    cmd2 = build_command("ffmpeg", Path("a.mp4"), Path("o.png"), Path("out.mp4"), land, 1, 20, t=T)
    assert "aac" in cmd2


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory):
    exe = ffmpeg_exe()
    p = tmp_path_factory.mktemp("v") / "src.mp4"
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30",
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-shortest", str(p)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("ffmpeg cannot create test video")
    return p


def test_real_ffmpeg_render(sample_video, tmp_path):
    from hh.render.video import render_reel

    ov = render_reel_overlay(KIT, headline="Test", out=tmp_path / "o.png")
    for fit in ("crop", "letterbox"):
        out, warns = render_reel(sample_video, ov, tmp_path / f"{fit}.mp4", 1.5, 6, fit=fit)
        info = probe(out)
        assert (info.width, info.height) == (1080, 1920) and info.has_audio
        assert 5.0 < info.duration < 7.5
        assert warns  # < 15s target


# ----------------------------------------------------------------- pipeline
@pytest.fixture
def env(session, tmp_path):
    st = Settings(_env_file=None, approver_1_phone="+17135550001", approver_2_phone="+17135550002",
                  hh_public_base_url="https://hh.example.com", data_dir=str(tmp_path / "data"))
    return st, LocalStorage(tmp_path / "s", "https://hh.example.com", "k")


def test_graphic_draft_end_to_end(session, env):
    st, store = env
    session.add(GAME)
    session.commit()
    d = make_graphic_draft(session, st, store, "game_day", game="next" if False else GAME.id)
    assert d.media_type == "image" and d.media_key.endswith(".jpg") and store.exists(d.media_key)
    assert "Dallas" in d.caption and d.status == "pending"
    with pytest.raises(PipelineError):
        make_graphic_draft(session, st, store, "player_spotlight")
    with pytest.raises(PipelineError):
        make_graphic_draft(session, st, store, "match_highlight")


def test_unknown_player_error(session, env):
    st, store = env
    with pytest.raises(PipelineError):
        make_graphic_draft(session, st, store, "player_spotlight", player="Nobody")


def test_reel_requires_cleared_rights(session, env, sample_video):
    st, store = env
    store.put_file("originals/a.mp4", sample_video)
    a = SourceAsset(drive_file_id="1", revision="1", name="a.mp4", kind="video", status="stored", storage_key="originals/a.mp4",
                    rights_status="unknown", opponent="Dallas")
    session.add(a)
    session.commit()
    with pytest.raises(PipelineError, match="rights"):
        make_reel_draft(session, st, store, a.id, 1, 6)
    a.rights_status = "cleared"
    d, warns = make_reel_draft(session, st, store, a.id, 1.5, 6)
    assert d.media_type == "reel" and store.exists(d.media_key) and "Dallas" in d.caption


def test_job_creates_draft_and_texts_approvers(session, env, monkeypatch):
    st, store = env
    session.add(Player(name="Sam Lee", number="7", position="Forward", active=True))
    session.commit()

    class Fake:
        sent = []

        def send(self, to, body):
            Fake.sent.append(to)

    from hh import sms
    sms.set_sender(Fake())
    monkeypatch.setattr(pipeline, "get_settings", lambda: st)
    monkeypatch.setattr(pipeline, "get_storage", lambda *_: store)
    monkeypatch.setattr(sms, "get_settings", lambda: st)
    jobs.enqueue(session, "make_graphic", {"template": "player_spotlight", "player": "Sam Lee"}, max_attempts=1)
    session.commit()
    jobs.run_until_empty()
    sms.set_sender(None)
    assert session.scalar(select(Draft)).template == "player_spotlight"
    assert sorted(Fake.sent) == ["+17135550001", "+17135550002"]


# ----------------------------------------------------------------- AI
def _openai(text, tin=100, tout=50):
    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": tin, "completion_tokens": tout}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def _st(**kw):
    return Settings(_env_file=None, ai_provider="openai", openai_api_key="k", openai_text_model="m", **kw)


def test_validate_caption_rules():
    base = "GAME DAY vs Dallas https://t.example/1 #HoustonHammers"
    must = ["Dallas", "https://t.example/1"]
    assert validate_caption("Big night vs Dallas! https://t.example/1 #HoustonHammers", base, must)
    assert validate_caption("Big night!", base, must) is None                                  # dropped a fact
    assert validate_caption("vs Dallas https://t.example/1 https://evil.example", base, must) is None  # new link
    assert validate_caption("vs Dallas https://t.example/1 @someone", base, must) is None             # new mention
    assert validate_caption("x" * 3000, base, must) is None


def test_polish_uses_valid_output_logs_cost_and_falls_back(session):
    base = "Game vs Dallas https://t.example/1"
    c = AiClient(_st(), _openai("Huge game vs Dallas https://t.example/1 !"))
    assert polish_caption(session, c, base, ["Dallas"], "fun", 2200).startswith("Huge game")
    u = session.scalar(select(AiUsage))
    assert u.tokens_in == 100 and u.cost_usd > 0
    c2 = AiClient(_st(), _openai("Totally unrelated"))
    assert polish_caption(session, c2, base, ["Dallas"], "fun", 2200) == base
    assert polish_caption(session, None, base, ["Dallas"], "fun", 2200) == base


def test_budget_cap_blocks_and_falls_back(session):
    st = _st(ai_monthly_budget_usd=0.0001)
    c = AiClient(st, _openai("ok vs Dallas"))
    c.complete(session, "s", "u", "t")           # first call allowed (spend 0)
    assert month_spend(session) > 0
    with pytest.raises(BudgetExceeded):
        c.complete(session, "s", "u", "t")
    assert polish_caption(session, c, "vs Dallas", ["Dallas"], "t", 2200) == "vs Dallas"


def test_gemini_parsing(session):
    def handler(req):
        assert "gemini-x:generateContent" in req.url.path
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "hello"}]}}],
                                         "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}})
    st = Settings(_env_file=None, ai_provider="gemini", gemini_api_key="k", gemini_model="gemini-x")
    assert AiClient(st, httpx.Client(transport=httpx.MockTransport(handler))).complete(session, "s", "u", "t") == "hello"
