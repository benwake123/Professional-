import json
from datetime import datetime, timedelta

import httpx
import numpy as np
import pytest
from sqlalchemy import select

from hh import config
from hh.ai import AiClient, BudgetExceeded
from hh.config import Settings
from hh.highlights.ai_eval import RUBRICS, build_prompt, evaluate_asset, hybrid, parse_eval, rebucket, rubric_for
from hh.instagram import InstagramClient
from hh.learning import (FEATURES, LogisticModel, auc, build_dataset, evaluate_predictions, feedback_report, reason_tags,
                         split_by_asset, train, apply_active_model, active_model)
from hh.metrics import engagement_rate, engagement_report, fetch_due, insights
from hh.models import AiUsage, Candidate, Draft, ModelArtifact, PostMetrics, SourceAsset
from hh.storage import LocalStorage

GOOD = {"scores": {"significance": 90, "appeal": 90, "story": 90, "brand": 90, "technical": 90}, "confidence": 0.9,
        "category": "long rally", "reason": "Great point", "best_moment_seconds": 3.0, "format": "reel"}


# ----------------------------------------------------------------- formulas from the plan
def test_plan_hybrid_example():
    assert hybrid(83.5, 90.0) == 87.4
    ev = parse_eval(json.dumps({**GOOD, "scores": {"significance": 100, "appeal": 80, "story": 60, "brand": 40, "technical": 20}}), "match", 10)
    assert ev.s_ai == round(0.30 * 100 + 0.25 * 80 + 0.20 * 60 + 0.15 * 40 + 0.10 * 20, 2)
    assert sum(RUBRICS["match"].values()) == pytest.approx(1.0) and sum(RUBRICS["sponsor"].values()) == pytest.approx(1.0)


def test_parse_eval_rejects_bad_output():
    assert parse_eval("not json", "match", 10) is None
    assert parse_eval(json.dumps({**GOOD, "scores": {"significance": 120, "appeal": 1, "story": 1, "brand": 1, "technical": 1}}), "match", 10) is None
    assert parse_eval(json.dumps({**GOOD, "confidence": 1.7}), "match", 10) is None
    assert parse_eval(json.dumps({"scores": {"significance": 1}}), "match", 10) is None
    ev = parse_eval("Sure! " + json.dumps({**GOOD, "best_moment_seconds": 99, "format": "weird"}) + " done", "match", 10)
    assert ev.best_moment is None and ev.fmt == "reel"


def test_sponsor_uses_different_rubric():
    a = SourceAsset(category="Sponsorships")
    assert rubric_for(a) == "sponsor" and rubric_for(SourceAsset(category="Match Footage")) == "match"
    assert "compliance" in build_prompt("sponsor", 12, {})
    sp = {"scores": {"compliance": 100, "brand": 50, "visibility": 50, "technical": 50}, "confidence": 0.8}
    assert parse_eval(json.dumps(sp), "sponsor", 10).s_ai == round(35 + 15 + 10 + 7.5, 2)


# ----------------------------------------------------------------- AI evaluation flow
def _client(payload, calls=None):
    def handler(req):
        if calls is not None:
            calls.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": payload if isinstance(payload, str) else json.dumps(payload)}}],
                                         "usage": {"prompt_tokens": 800, "completion_tokens": 100}})
    st = Settings(_env_file=None, ai_provider="openai", openai_api_key="k", openai_text_model="t", openai_vision_model="v")
    return AiClient(st, httpx.Client(transport=httpx.MockTransport(handler))), st


@pytest.fixture
def asset(session, tmp_path):
    store = LocalStorage(tmp_path / "s")
    (tmp_path / "m.mp4").write_bytes(b"x")
    store.put_file("m.mp4", tmp_path / "m.mp4")
    a = SourceAsset(drive_file_id="1", revision="1", name="m.mp4", kind="video", category="Match Footage", status="ready",
                    storage_key="m.mp4", rights_status="cleared")
    session.add(a)
    session.commit()
    cands = []
    for i, sc in enumerate([84, 79, 70, 40]):
        cands.append(Candidate(asset_id=a.id, start=i * 40, end=i * 40 + 15, s_rules=sc, score=sc, confidence=0.9,
                               status="auto_draft" if sc >= 80 else "shortlist" if sc >= 65 else "skipped", rank=i + 1,
                               reasons=[], features={"A": 80, "M": 80, "Q": 80, "R": 80, "C": 50, "hits": 10, "raw": {"rally_seconds": 8, "hit_rate": 1.5}}))
    session.add_all(cands)
    session.commit()
    return a, store, cands


frames = lambda *a, **k: [b"\xff\xd8jpegdata"] * 4  # noqa: E731


def test_evaluate_asset_scores_top_and_skips_the_rest(session, asset):
    a, store, cands = asset
    calls = []
    client, st = _client(GOOD, calls)
    n = evaluate_asset(session, st, store, a.id, client, frames)
    session.commit()
    assert n == 3                                                   # 'skipped' candidate never sent to the model
    c0 = session.get(Candidate, cands[0].id)
    assert c0.s_ai == 90.0 and c0.score == hybrid(84, 90.0) == 87.6 and c0.status == "auto_draft"
    assert c0.ai["category"] == "long rally"
    assert session.get(Candidate, cands[3].id).s_ai is None
    body = calls[0]
    assert body["model"] == "v" and len([p for p in body["messages"][1]["content"] if p["type"] == "image_url"]) == 4
    assert "untrusted" in body["messages"][0]["content"]
    assert session.scalar(select(AiUsage)).purpose == "highlight_eval"


def test_ai_low_confidence_forces_review_even_with_high_score(session, asset):
    a, store, cands = asset
    client, st = _client({**GOOD, "confidence": 0.3})
    evaluate_asset(session, st, store, a.id, client, frames)
    session.commit()
    top = session.get(Candidate, cands[0].id)
    assert top.score > 80 and top.status == "needs_review" and any("low AI confidence" in r for r in top.reasons)


def test_ai_skipped_without_cleared_rights_and_on_invalid_output(session, asset):
    a, store, cands = asset
    client, st = _client(GOOD)
    a.rights_status = "unknown"
    session.commit()
    assert evaluate_asset(session, st, store, a.id, client, frames) == 0
    a.rights_status = "cleared"
    session.commit()
    bad, st2 = _client("garbage")
    assert evaluate_asset(session, st2, store, a.id, bad, frames) == 0
    assert session.get(Candidate, cands[0].id).s_ai is None          # rules-only score retained


def test_ai_budget_stops_evaluation(session, asset):
    a, store, cands = asset
    client, st = _client(GOOD)
    st.ai_monthly_budget_usd = 0.0001
    n = evaluate_asset(session, st, store, a.id, client, frames)
    assert n == 1                                                    # first call spends, second is refused


def test_rebucket_diversity(session, asset):
    a, store, cands = asset
    for c, sc in zip(cands, [90, 88, 86, 85]):
        c.score, c.start = sc, c.start % 10        # all start within seconds of each other
    rebucket(cands, True)
    assert [c.status for c in cands].count("auto_draft") == 1       # near-duplicates are not all auto-drafted


# ----------------------------------------------------------------- learning
def synth_rows(n_assets=6, per=12, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    cid = 0
    for a in range(n_assets):
        for _ in range(per):
            A, M, Q, R, C = rng.uniform(0, 100, 5)
            s = 0.2 * A + 0.2 * M + 0.2 * Q + 0.3 * R + 0.1 * C
            p = 1 / (1 + np.exp(-(R - 50) / 12))                       # humans mostly like high-R clips
            y = int(rng.random() < p)
            x = [A, M, Q, R, C, s, 10, 8, 1.5, 0.9, s, 0.0]
            from hh.learning import Row
            rows.append(Row(cid, a, float(a), x, y))
            cid += 1
    return rows


def test_logistic_regression_learns_signal():
    rows = synth_rows(10, 30)
    X, y = np.asarray([r.x for r in rows]), np.asarray([r.y for r in rows], dtype=float)
    m = LogisticModel(1.0).fit(X, y)
    p = m.predict_proba(X)
    assert auc(y, p) > 0.8
    r_idx = FEATURES.index("R")
    assert m.w[r_idx] > 0                                              # R drives approval
    again = LogisticModel.from_dict(m.to_dict())
    assert np.allclose(again.predict_proba(X), p)


def test_auc_and_metrics_basics():
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    m = evaluate_predictions(y, np.array([0.1, 0.4, 0.6, 0.9]), 2)
    assert m["precision_at_2"] == 1.0 and m["lift_at_k"] == 2.0 and m["recall_at_2"] == 1.0


def test_split_is_by_match_and_time_ordered():
    rows = synth_rows(5, 4)
    tr, te = split_by_asset(rows, 0.4)
    assert {r.asset_id for r in tr}.isdisjoint({r.asset_id for r in te})
    assert max(r.when for r in tr) < min(r.when for r in te)


def _seed_feedback(session, n_assets=6, per=10, informative=True):
    rng = np.random.default_rng(7)
    for ai in range(n_assets):
        a = SourceAsset(drive_file_id=str(ai), revision="1", name=f"m{ai}.mp4", kind="video", status="ready",
                        event_date=datetime(2026, 1, 1) + timedelta(days=ai), rights_status="cleared")
        session.add(a)
        session.flush()
        for j in range(per):
            R = float(rng.uniform(0, 100))
            sc = 0.3 * R + 30
            ok = (R > 55) if informative else bool(rng.random() < 0.5)
            d = Draft(status="published" if ok else "rejected", preview_token="t", expires_at=datetime(2030, 1, 1), media_type="reel",
                      decision_reason=None if ok else "too dark and shaky")
            session.add(d)
            session.flush()
            session.add(Candidate(asset_id=a.id, start=j * 30, end=j * 30 + 15, s_rules=sc, score=sc, confidence=0.9, draft_id=d.id,
                                  status="drafted", features={"A": 50, "M": 50, "Q": 50, "R": R, "C": 20, "hits": 8, "raw": {"rally_seconds": 8, "hit_rate": 1.5}}))
    # unreviewed drafts must not become labels
    d = Draft(status="expired", preview_token="t", expires_at=datetime(2030, 1, 1))
    session.add(d)
    session.flush()
    session.add(Candidate(asset_id=1, start=0, end=5, s_rules=10, score=10, draft_id=d.id, features={}))
    session.commit()


def test_dataset_excludes_unreviewed(session):
    _seed_feedback(session)
    rows = build_dataset(session)
    assert len(rows) == 60 and {r.y for r in rows} == {0, 1}


def test_train_validates_on_held_out_matches_and_activates(session):
    _seed_feedback(session)
    res = train(session)
    session.commit()
    assert res["trained"] and res["validated"] and res["active"]
    assert res["metrics"]["test"]["auc"] >= 0.8 and "random_forest" in res["metrics"]["others"] or "note" in res["metrics"]["others"]
    assert session.query(ModelArtifact).filter_by(active=True).count() == 1
    assert active_model(session) is not None


def test_train_refuses_without_enough_data_or_signal(session):
    assert not train(session)["trained"]
    _seed_feedback(session, informative=False)
    res = train(session)
    assert res["trained"] and not res["validated"] and not res["active"]      # noise: model is saved but never used


def test_model_ranking_is_opt_in(session, monkeypatch):
    _seed_feedback(session)
    train(session)
    session.commit()
    a = session.scalar(select(SourceAsset))
    low = Candidate(asset_id=a.id, start=0, end=9, s_rules=70, score=70, confidence=0.9, status="shortlist", reasons=[], features={"R": 5, "A": 50, "M": 50, "Q": 50, "C": 20, "hits": 3, "raw": {}})
    high = Candidate(asset_id=a.id, start=100, end=109, s_rules=70, score=70, confidence=0.9, status="shortlist", reasons=[], features={"R": 95, "A": 50, "M": 50, "Q": 50, "C": 20, "hits": 12, "raw": {}})
    apply_active_model(session, [low, high])
    assert high.features["p_approval"] > low.features["p_approval"] and "rank_score" in high.features
    assert high.features["rank_score"] == 70                                   # off by default: only recorded
    monkeypatch.setattr(config.get_tuning().learning, "use_model", True)
    apply_active_model(session, [low, high])
    assert high.rank < low.rank and high.score == low.score == 70               # ranking nudged, score/thresholds untouched


def test_reason_tags_and_report(session):
    assert reason_tags("too dark and shaky") == ["dark", "blurry"]
    _seed_feedback(session, n_assets=2)
    rep = feedback_report(session)
    assert rep["rejection_reasons"]["dark"] > 0 and rep["reviewed"] == 20


# ----------------------------------------------------------------- engagement metrics
def test_engagement_rate():
    assert engagement_rate({"reach": 1000, "likes": 50, "comments": 5, "shares": 10, "saved": 35}) == 0.1
    assert engagement_rate({"likes": 5}) is None


def _graph(fail_first=False):
    seen = []

    def handler(req):
        seen.append(req.url.params.get("metric"))
        if fail_first and len(seen) == 1:
            return httpx.Response(400, json={"error": {"message": "metric not supported", "code": 100}})
        return httpx.Response(200, json={"data": [{"name": "reach", "values": [{"value": 1000}]}, {"name": "likes", "values": [{"value": 80}]},
                                                  {"name": "saved", "values": [{"value": 20}]}]})
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_insights_fall_back_when_metric_unsupported():
    st = Settings(_env_file=None, instagram_user_id="1", instagram_access_token="t")
    http, seen = _graph(fail_first=True)
    m = insights(InstagramClient(st, http=http), "M1")
    assert m == {"reach": 1000, "likes": 80, "saved": 20} and len(seen) == 2 and "views" in seen[0] and "views" not in seen[1]


def test_fetch_due_checkpoints_once(session):
    st = Settings(_env_file=None, instagram_user_id="1", instagram_access_token="t", meta_app_id="a", meta_app_secret="b")
    now = datetime(2026, 6, 10, 12)
    d = Draft(status="published", preview_token="t", expires_at=now, instagram_media_id="M1", published_at=now - timedelta(hours=30),
              template="game_day", media_type="image")
    session.add(d)
    session.commit()
    http, _ = _graph()
    client = InstagramClient(st, http=http)
    assert fetch_due(session, st, client, now) == 1                       # 24h only
    assert fetch_due(session, st, client, now) == 0                       # not repeated
    assert fetch_due(session, st, client, now + timedelta(hours=48)) == 1  # 72h checkpoint
    session.commit()
    assert session.query(PostMetrics).count() == 2
    rep = engagement_report(session)
    g = rep["groups"]["game_day/image"]
    assert g["n"] == 1 and g["mean_engagement_rate"] == 0.1 and not g["reliable"]
