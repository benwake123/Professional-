"""Learning from human feedback.

Labels come only from clips humans actually saw: approved/published -> 1,
rejected -> 0. Expired, held and never-drafted clips are NOT labeled as
rejected. A logistic regression  P(approve | x) = 1 / (1 + exp(-(b0 + b.x)))
is fitted (NumPy, L2-regularised), validated on whole held-out matches (split
by asset in time order, never by clip, to avoid leakage) and only activated if
it beats the baseline. Caveat: labels only exist for clips that were drafted,
so the model learns *among shortlisted clips* (selection bias)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from hh.audit import audit
from hh.config import get_tuning
from hh.models import Candidate, Draft, ModelArtifact, SourceAsset

log = logging.getLogger(__name__)
FEATURES = ["A", "M", "Q", "R", "C", "s_rules", "hits", "rally_seconds", "hit_rate", "confidence", "s_ai", "has_ai"]
POSITIVE = ("approved", "publishing", "published", "publish_failed")
NEGATIVE = ("rejected",)


def candidate_vector(c: Candidate) -> list[float]:
    f = c.features or {}
    raw = f.get("raw") or {}
    return [float(f.get("A", 0)), float(f.get("M", 0)), float(f.get("Q", 0)), float(f.get("R", 0)), float(f.get("C", 0)),
            float(c.s_rules), float(f.get("hits", 0)), float(raw.get("rally_seconds", 0)), float(raw.get("hit_rate", 0)),
            float(c.confidence), float(c.s_ai if c.s_ai is not None else c.s_rules), 1.0 if c.s_ai is not None else 0.0]


@dataclass
class Row:
    cand_id: int
    asset_id: int
    when: float
    x: list[float]
    y: int


def build_dataset(s: Session) -> list[Row]:
    """One row per human-judged candidate: a direct review label wins, otherwise the outcome of its draft."""
    rows: list[Row] = []
    q = (select(Candidate, Draft, SourceAsset).join(SourceAsset, SourceAsset.id == Candidate.asset_id)
         .outerjoin(Draft, Draft.id == Candidate.draft_id))
    for c, d, a in s.execute(q):
        if c.label is not None:
            y = int(c.label)
        elif d is not None and d.status in POSITIVE:
            y = 1
        elif d is not None and d.status in NEGATIVE:
            y = 0
        else:
            continue  # pending / held / expired / never reviewed: no human verdict -> no label
        when = (a.event_date or a.created_at).timestamp()
        rows.append(Row(c.id, c.asset_id, when, candidate_vector(c), y))
    return rows


# ------------------------------------------------------------------ logistic regression
class LogisticModel:
    def __init__(self, l2: float = 1.0):
        self.l2, self.w, self.b = l2, None, 0.0
        self.mu = self.sd = None

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 50) -> "LogisticModel":
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        beta = np.zeros(Z.shape[1])
        reg = np.eye(Z.shape[1]) * self.l2
        reg[0, 0] = 0.0                                  # do not penalise the intercept
        for _ in range(iters):                           # Newton-Raphson (IRLS)
            p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
            grad = Z.T @ (p - y) + reg @ beta
            H = (Z * (p * (1 - p))[:, None]).T @ Z + reg + 1e-8 * np.eye(Z.shape[1])
            step = np.linalg.solve(H, grad)
            beta -= step
            if np.abs(step).max() < 1e-7:
                break
        self.b, self.w = float(beta[0]), beta[1:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.b + ((X - self.mu) / self.sd) @ self.w
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def to_dict(self) -> dict:
        return {"features": FEATURES, "b": self.b, "w": self.w.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(), "l2": self.l2}

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticModel":
        m = cls(d.get("l2", 1.0))
        m.b, m.w, m.mu, m.sd = d["b"], np.asarray(d["w"]), np.asarray(d["mu"]), np.asarray(d["sd"])
        return m


# ------------------------------------------------------------------ metrics
def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = p.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(p):
        m = p == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 5) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges, edges[1:]):
        m = (p >= lo) & ((p < hi) | (hi == 1.0) & (p <= hi))
        if m.any():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_predicted": round(float(p[m].mean()), 3),
                        "observed_rate": round(float(y[m].mean()), 3)})
    return out


def evaluate_predictions(y: np.ndarray, p: np.ndarray, k: int) -> dict:
    base = float(y.mean())
    order = np.argsort(-p)[:k]
    prec = float(y[order].mean()) if len(order) else None
    eps = 1e-9
    return {"n": int(len(y)), "base_rate": round(base, 3), "auc": None if auc(y, p) is None else round(auc(y, p), 3),
            "brier": round(float(((p - y) ** 2).mean()), 4),
            "log_loss": round(float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()), 4),
            f"precision_at_{k}": None if prec is None else round(prec, 3),
            "lift_at_k": None if prec is None or base == 0 else round(prec / base, 2),
            f"recall_at_{k}": round(float(y[order].sum() / y.sum()), 3) if y.sum() else None,
            "calibration": reliability(y, p)}


def split_by_asset(rows: list[Row], test_fraction: float) -> tuple[list[Row], list[Row]]:
    """Whole matches go to test, the most recent ones (time-ordered split)."""
    assets = sorted({r.asset_id for r in rows}, key=lambda a: min(r.when for r in rows if r.asset_id == a))
    n_test = max(1, int(round(len(assets) * test_fraction)))
    test_assets = set(assets[-n_test:])
    return [r for r in rows if r.asset_id not in test_assets], [r for r in rows if r.asset_id in test_assets]


def _arrays(rows: list[Row]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray([r.x for r in rows], dtype=float), np.asarray([r.y for r in rows], dtype=float)


def compare_models(Xtr, ytr, Xte, yte) -> dict:
    """Optional comparison with random forest / gradient boosting (needs scikit-learn)."""
    try:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    except ImportError:
        return {"note": "scikit-learn not installed; comparison skipped"}
    out = {}
    for name, m in (("random_forest", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0)),
                    ("gradient_boosting", GradientBoostingClassifier(random_state=0))):
        m.fit(Xtr, ytr)
        a = auc(yte, m.predict_proba(Xte)[:, 1])
        out[name] = {"auc": None if a is None else round(a, 3)}
    return out


def train(s: Session, activate: bool = True) -> dict:
    t = get_tuning().learning
    rows = build_dataset(s)
    y_all = np.asarray([r.y for r in rows])
    if len(rows) < t.min_labeled or min((y_all == 1).sum(), (y_all == 0).sum()) < t.min_per_class:
        return {"trained": False, "reason": f"need >= {t.min_labeled} reviewed clips with >= {t.min_per_class} of each verdict; "
                                            f"have {len(rows)} ({int((y_all == 1).sum())} approved / {int((y_all == 0).sum())} rejected)"}
    train_rows, test_rows = split_by_asset(rows, t.test_fraction)
    if len({r.asset_id for r in rows}) < 2 or not test_rows or not train_rows:
        return {"trained": False, "reason": "need clips from at least 2 different matches to validate on unseen matches"}
    Xtr, ytr = _arrays(train_rows)
    Xte, yte = _arrays(test_rows)
    model = LogisticModel(t.l2).fit(Xtr, ytr)
    metrics = {"test": evaluate_predictions(yte, model.predict_proba(Xte), t.precision_k),
               "train": evaluate_predictions(ytr, model.predict_proba(Xtr), t.precision_k),
               "baseline": {"always_rank_by_s_rules_auc": round(auc(yte, Xte[:, FEATURES.index("s_rules")]) or 0, 3)},
               "others": compare_models(Xtr, ytr, Xte, yte)}
    test_auc = metrics["test"]["auc"]
    lift = metrics["test"]["lift_at_k"]
    validated = test_auc is not None and test_auc >= t.min_auc and (lift is None or lift >= 1.0)
    # final model uses all data once validated on held-out matches
    final = LogisticModel(t.l2).fit(*_arrays(rows)) if validated else model
    art = ModelArtifact(payload=final.to_dict(), metrics={**metrics, "validated": validated}, n_train=len(train_rows),
                        n_test=len(test_rows), active=False)
    s.add(art)
    s.flush()
    if validated and activate:
        s.execute(update(ModelArtifact).where(ModelArtifact.id != art.id).values(active=False))
        art.active = True
    audit(s, "system", "model_trained", subject=str(art.id), detail={"validated": validated, "auc": test_auc})
    return {"trained": True, "model_id": art.id, "validated": validated, "active": art.active, "metrics": metrics,
            "note": "Used for ranking only if `learning.use_model: true` in config/settings.yaml"}


def active_model(s: Session) -> LogisticModel | None:
    art = s.scalar(select(ModelArtifact).where(ModelArtifact.active).order_by(ModelArtifact.id.desc()))
    return LogisticModel.from_dict(art.payload) if art else None


def apply_active_model(s: Session, rows: list[Candidate]) -> None:
    """Store P(approve) on each candidate; optionally nudge ranking (never thresholds)."""
    t = get_tuning().learning
    model = active_model(s)
    if model is None or not rows:
        return
    p = model.predict_proba(np.asarray([candidate_vector(c) for c in rows], dtype=float))
    for c, pi in zip(rows, p):
        f = dict(c.features or {})
        f["p_approval"] = round(float(pi), 3)
        f["rank_score"] = c.score + (t.rank_boost * (2 * float(pi) - 1) if t.use_model else 0.0)
        c.features = f
    if t.use_model:
        from hh.highlights.ai_eval import rebucket

        asset = s.get(SourceAsset, rows[0].asset_id)
        rebucket(rows, bool(asset and asset.rights_status == "cleared"))


# ------------------------------------------------------------------ reasons
REASON_TAGS = {"dark": ["dark", "lighting", "exposure"], "blurry": ["blur", "shaky", "shake", "focus"], "boring": ["boring", "slow", "dull"],
               "off_brand": ["brand", "logo", "color", "colour"], "cropped": ["crop", "cut off", "framing"],
               "wrong_info": ["wrong", "incorrect", "name", "score"], "audio": ["audio", "sound", "loud", "music"]}


def reason_tags(reason: str | None) -> list[str]:
    low = (reason or "").lower()
    return [tag for tag, kws in REASON_TAGS.items() if any(k in low for k in kws)]


def feedback_report(s: Session) -> dict:
    """Human-readable summary: why clips get rejected, and approval rate by template."""
    drafts = list(s.scalars(select(Draft).where(Draft.status.in_(POSITIVE + NEGATIVE))))
    tags: dict[str, int] = {}
    by_tpl: dict[str, list[int]] = {}
    for d in drafts:
        by_tpl.setdefault(d.template, []).append(1 if d.status in POSITIVE else 0)
        if d.status in NEGATIVE:
            for tg in reason_tags(d.decision_reason) or ["(no reason given)"]:
                tags[tg] = tags.get(tg, 0) + 1
    return {"reviewed": len(drafts), "rejection_reasons": dict(sorted(tags.items(), key=lambda x: -x[1])),
            "approval_rate_by_template": {k: {"n": len(v), "rate": round(sum(v) / len(v), 2)} for k, v in by_tpl.items()}}
