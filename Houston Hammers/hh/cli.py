"""Command line: python -m hh <command>"""
from __future__ import annotations

import argparse
import shutil
import sys

from hh import db
from hh.config import CREDENTIALS_FILE, PROJECT_ROOT, get_settings
from hh.logging_setup import setup_logging
from hh.preflight import ERROR, format_report, run_preflight
from hh.util import gen_secret


def cmd_init(_: argparse.Namespace) -> int:
    example = PROJECT_ROOT / "credentials.env.example"
    if CREDENTIALS_FILE.exists():
        print(f"{CREDENTIALS_FILE} already exists - not overwriting.")
        return 0
    shutil.copy(example, CREDENTIALS_FILE)
    print(f"Created {CREDENTIALS_FILE}. Fill it in as you get access, then run: python -m hh preflight")
    return 0


def cmd_preflight(a: argparse.Namespace) -> int:
    results = run_preflight(get_settings(), live=a.live)
    print(format_report(results))
    return 1 if any(r.status == ERROR for r in results) else 0


def cmd_initdb(_: argparse.Namespace) -> int:
    db.init_db()
    print("Database ready.")
    return 0


def cmd_ingest(_: argparse.Namespace) -> int:
    from hh.drive import GoogleDriveClient
    from hh.ingest import run_ingest
    from hh.storage import get_storage

    s = get_settings()
    if s.missing("google"):
        print("Missing credentials:", ", ".join(s.missing("google")))
        return 2
    db.init_db()
    with db.session_scope() as sess:
        print(run_ingest(sess, GoogleDriveClient(s), get_storage(s)))
    return 0


def cmd_sync_sheets(_: argparse.Namespace) -> int:
    from hh.knowledge import GoogleSheetsClient, sync_knowledge

    s = get_settings()
    if s.missing("sheets"):
        print("Missing credentials:", ", ".join(s.missing("sheets")))
        return 2
    db.init_db()
    with db.session_scope() as sess:
        rep = sync_knowledge(sess, GoogleSheetsClient(s), s.timezone)
    print(rep)
    for e in rep.errors:
        print("  -", e)
    return 0


def cmd_worker(a: argparse.Namespace) -> int:
    import time

    from hh import jobs
    import hh.approvals, hh.comments, hh.dm, hh.highlights.service, hh.metrics, hh.ingest, hh.pipeline, hh.publisher  # noqa: F401,E401  register job handlers and tasks

    db.init_db()
    if a.once:
        print(f"ran {jobs.run_until_empty()} job(s)")
        return 0
    from hh import scheduler

    while True:
        scheduler.tick()
        while jobs.run_one():
            pass
        time.sleep(a.interval)


def cmd_asset_rights(a: argparse.Namespace) -> int:
    from hh.models import SourceAsset

    with db.session_scope() as sess:
        asset = sess.get(SourceAsset, a.asset_id)
        if not asset:
            print("no such asset")
            return 1
        asset.rights_status = a.status
        print(f"asset {asset.id} ({asset.name}) rights -> {a.status}")
    return 0


def cmd_draft_from_asset(a: argparse.Namespace) -> int:
    """Create a draft from an ingested asset and text it to the approvers
    (the Week 3 demonstration: manually chosen clip -> SMS approvals)."""
    from hh import approvals
    from hh.models import SourceAsset
    from hh.sms import deliver, get_sender

    s_ = get_settings()
    with db.session_scope() as sess:
        asset = sess.get(SourceAsset, a.asset_id)
        if not asset or not asset.storage_key:
            print("asset not found or not stored")
            return 1
        if asset.rights_status != "cleared":
            print(f"asset rights are '{asset.rights_status}': run `python -m hh asset-rights {asset.id} cleared` first")
            return 1
        d = approvals.create_draft(sess, caption=a.caption, media_key=asset.storage_key,
                                   media_type="reel" if asset.kind == "video" else "image", asset_id=asset.id)
        res = approvals.submit_for_approval(sess, d, s_)
        sender = get_sender(s_)
        for o in res.outbound:
            deliver(sess, sender, o.to, o.body, o.related)
        print(f"Draft #{d.code} created; {len(res.outbound)} approver(s) texted.")
    return 0


def _run_inline(job_type: str, payload: dict) -> int:
    from hh import jobs, pipeline  # noqa: F401

    db.init_db()
    with db.session_scope() as sess:
        jobs.enqueue(sess, job_type, payload, max_attempts=1)
    jobs.run_until_empty()
    with db.session_scope() as sess:
        from sqlalchemy import select

        from hh.models import Job
        job = sess.scalars(select(Job).where(Job.type == job_type).order_by(Job.id.desc())).first()
        if job.status != "done":
            print("FAILED:", job.last_error)
            return 1
    print("Draft created and approvers texted (see `python -m hh status`).")
    return 0


def cmd_make_graphic(a: argparse.Namespace) -> int:
    return _run_inline("make_graphic", dict(template=a.template, game=a.game, player=a.player, sponsor=a.sponsor,
                                            title=a.title or "", subtitle=a.subtitle or "", asset_id=a.asset))


def cmd_make_reel(a: argparse.Namespace) -> int:
    return _run_inline("make_reel", dict(asset_id=a.asset_id, start=a.start, end=a.end, template=a.template, title=a.title or "",
                                         game=a.game, players=a.players.split(",") if a.players else None, fit=a.fit,
                                         focus_x=a.focus, sponsor=a.sponsor))


def cmd_status(_: argparse.Namespace) -> int:
    from sqlalchemy import select

    from hh.models import Draft

    db.init_db()
    with db.session_scope() as sess:
        for d in sess.scalars(select(Draft).order_by(Draft.id.desc()).limit(20)):
            print(f"#{d.code} v{d.revision} {d.status:<15} {d.media_type:<8} {d.template:<18} {d.caption[:50]!r}")
    return 0


def cmd_classify(a: argparse.Namespace) -> int:
    """Dry run: show what the comment bot would do with a comment. Sends nothing."""
    from hh import comments
    from hh.models import Comment
    from hh.util import utcnow

    s_ = get_settings()
    db.init_db()
    with db.session_scope() as sess:
        c = Comment(ig_comment_id="dry-run", username=a.user, text=a.text, parent_id=None)
        d = comments.decide(sess, s_, c, utcnow())
        print(f"action={d.action} intent={d.intent} confidence={d.confidence} category={d.category}\nreason={d.reason}\nreply={d.reply}")
        sess.rollback()
    return 0


def cmd_analyze(a: argparse.Namespace) -> int:
    from hh.highlights.service import analyze_asset
    from hh.storage import get_storage

    s_ = get_settings()
    db.init_db()
    with db.session_scope() as sess:
        rows = analyze_asset(sess, s_, get_storage(s_), a.asset_id)
        _print_candidates(rows)
    return 0


def _print_candidates(rows) -> None:
    print(f"{'id':>4} {'rank':>4} {'asset':>5} {'start':>7} {'end':>7} {'score':>6} {'conf':>5}  status       reasons")
    for r in rows:
        print(f"{r.id:>4} {r.rank or 0:>4} {r.asset_id:>5} {r.start:>7.1f} {r.end:>7.1f} {r.score:>6.1f} {r.confidence:>5.2f}  {r.status:<12} {'; '.join(r.reasons or [])}")


def cmd_candidates(a: argparse.Namespace) -> int:
    from sqlalchemy import select

    from hh.models import Candidate

    db.init_db()
    with db.session_scope() as sess:
        q = select(Candidate).order_by(Candidate.asset_id, Candidate.rank)
        if a.asset:
            q = q.where(Candidate.asset_id == a.asset)
        _print_candidates(sess.scalars(q).all())
    return 0


def cmd_candidate_draft(a: argparse.Namespace) -> int:
    from hh.models import Candidate

    db.init_db()
    with db.session_scope() as sess:
        c = sess.get(Candidate, a.candidate_id)
        if not c:
            print("no such candidate")
            return 1
        payload = dict(asset_id=c.asset_id, start=c.start, end=c.end, template="match_highlight", title=a.title or "",
                       candidate_id=c.id, score=c.score, fit=a.fit)
    return _run_inline("make_reel", payload)


def cmd_calibrate(a: argparse.Namespace) -> int:
    from pathlib import Path

    import numpy as np

    from hh.highlights.scoring import DEFAULT_PROFILE, Calibration
    from hh.highlights.service import analyze_file

    raw: dict[str, list[float]] = {k: [] for k in DEFAULT_PROFILE}
    for f in a.files:
        for c in analyze_file(Path(f)):
            for k, v in c.raw.items():
                if k in raw:
                    raw[k].append(float(v))
    cal = Calibration()
    for k, vals in raw.items():
        if len(vals) >= 5:
            lo, hi = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
            if hi > lo:
                cal.profile[k] = (round(lo, 3), round(hi, 3))
    cal.save()
    print("Saved config/calibration.json:", cal.profile)
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    import json

    from sqlalchemy import select

    from hh.highlights.evaluation import evaluate
    from hh.models import Candidate

    labels = json.load(open(a.labels))
    db.init_db()
    with db.session_scope() as sess:
        by: dict[str, list] = {}
        for c in sess.scalars(select(Candidate)):
            by.setdefault(str(c.asset_id), []).append((c.start, c.end, c.score))
    print(json.dumps(evaluate(by, labels, a.k, a.iou), indent=2))
    return 0


def cmd_ai_eval(a: argparse.Namespace) -> int:
    from hh.highlights.ai_eval import evaluate_asset
    from hh.models import Candidate
    from hh.storage import get_storage
    from sqlalchemy import select

    s_ = get_settings()
    db.init_db()
    with db.session_scope() as sess:
        n = evaluate_asset(sess, s_, get_storage(s_), a.asset_id)
        print(f"scored {n} candidate(s) with the model (needs cleared rights + AI_PROVIDER configured)")
        _print_candidates(sess.scalars(select(Candidate).where(Candidate.asset_id == a.asset_id).order_by(Candidate.rank)).all())
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    import json

    from hh import learning

    db.init_db()
    with db.session_scope() as sess:
        print(json.dumps(learning.train(sess, activate=not a.no_activate), indent=2))
    return 0


def cmd_learn_report(_: argparse.Namespace) -> int:
    import json

    from hh import learning, metrics

    db.init_db()
    with db.session_scope() as sess:
        print(json.dumps({"feedback": learning.feedback_report(sess), "engagement": metrics.engagement_report(sess)}, indent=2))
    return 0


def cmd_fetch_metrics(_: argparse.Namespace) -> int:
    from hh import metrics

    db.init_db()
    with db.session_scope() as sess:
        print(f"stored {metrics.fetch_due(sess, get_settings())} metric snapshot(s)")
    return 0


def cmd_backup(a: argparse.Namespace) -> int:
    from pathlib import Path

    from hh import backup

    print("Backup written:", backup.backup(get_settings(), Path(a.dir)))
    return 0


def cmd_restore(a: argparse.Namespace) -> int:
    from pathlib import Path

    from hh import backup

    backup.restore(get_settings(), Path(a.file))
    print("Restored. Restart the app and worker.")
    return 0


def cmd_stats(a: argparse.Namespace) -> int:
    import json

    from hh import dashboard_data

    db.init_db()
    with db.session_scope() as sess:
        print(json.dumps(dashboard_data.kpis(sess, a.days), indent=2, default=str))
    return 0


def cmd_check_production(_: argparse.Namespace) -> int:
    from hh.hardening import production_problems

    probs = production_problems(get_settings())
    print("\n".join(f"[!] {p}" for p in probs) or "Production checks passed.")
    return 1 if probs else 0


def cmd_subscribe_webhooks(a: argparse.Namespace) -> int:
    """Subscribe the Instagram account to webhook fields (run once after the token is set)."""
    from hh.instagram import InstagramClient

    s_ = get_settings()
    if s_.missing("instagram"):
        print("Missing credentials:", ", ".join(s_.missing("instagram")))
        return 2
    fields = a.fields.split(",")
    print("subscribed" if InstagramClient(s_).subscribe_webhooks(fields) else "failed", fields)
    return 0


def cmd_team_check(a: argparse.Namespace) -> int:
    """Show which team is detected in a time range; --colors lists dominant jersey colours to put in brand.yaml."""
    from pathlib import Path

    import numpy as np

    from hh.highlights import team
    from hh.render.brand import load_brand
    from hh.render.video import ffmpeg_exe

    exe, p = ffmpeg_exe(), Path(a.file)
    frames = team.sample_frames(exe, p, a.start, a.end, a.frames)
    if a.colors:
        for hexc, share in team.dominant_colors(frames, a.k):
            print(hexc, share)
        return 0
    j = load_brand().jerseys
    st = team.classify(frames, j.ours, j.opponent, j.tolerance)
    print(f"our_share={st.team_share} our_visible={st.team_visible} our_px={st.ours_px} opp_px={st.opp_px}")
    return 0


def cmd_export_review(a: argparse.Namespace) -> int:
    from pathlib import Path

    from hh.highlights.review import export_review
    from hh.storage import get_storage

    db.init_db()
    with db.session_scope() as sess:
        print("Wrote", export_review(sess, get_storage(get_settings()), a.asset_id, Path(a.dir), a.n))
    print("Watch each clip, fill the `label` column (1 = good highlight, 0 = not), then run: python -m hh import-labels", Path(a.dir) / "labels.csv")
    return 0


def cmd_import_labels(a: argparse.Namespace) -> int:
    from pathlib import Path

    from hh.highlights.review import import_labels

    db.init_db()
    with db.session_scope() as sess:
        print(import_labels(sess, Path(a.csv)))
    return 0


def cmd_tick(_: argparse.Namespace) -> int:
    from hh import comments, dm, pipeline, publisher, scheduler  # noqa: F401

    db.init_db()
    scheduler.tick()
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("hh.api.app:app", host=a.host, port=a.port, reload=a.reload)
    return 0


def cmd_gen_secret(_: argparse.Namespace) -> int:
    print(gen_secret())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hh")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create credentials.env from the template").set_defaults(fn=cmd_init)
    pf = sub.add_parser("preflight", help="show which credentials are missing")
    pf.add_argument("--live", action="store_true", help="also test the real accounts")
    pf.set_defaults(fn=cmd_preflight)
    sub.add_parser("initdb", help="create/upgrade database tables").set_defaults(fn=cmd_initdb)
    sv = sub.add_parser("serve", help="run the web backend")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(fn=cmd_serve)
    sub.add_parser("ingest", help="pull new files from the Shared Drive").set_defaults(fn=cmd_ingest)
    sub.add_parser("sync-sheets", help="sync staff Google Sheet into the database").set_defaults(fn=cmd_sync_sheets)
    wk = sub.add_parser("worker", help="run the background job worker")
    wk.add_argument("--once", action="store_true", help="drain the queue and exit")
    wk.add_argument("--interval", type=float, default=5.0)
    wk.set_defaults(fn=cmd_worker)
    ar = sub.add_parser("asset-rights", help="set footage rights for an asset")
    ar.add_argument("asset_id", type=int)
    ar.add_argument("status", choices=["unknown", "cleared", "restricted"])
    ar.set_defaults(fn=cmd_asset_rights)
    da = sub.add_parser("draft-from-asset", help="create a draft from an asset and text the approvers")
    da.add_argument("asset_id", type=int)
    da.add_argument("--caption", required=True)
    da.set_defaults(fn=cmd_draft_from_asset)
    mg = sub.add_parser("make-graphic", help="render a branded graphic draft and text the approvers")
    mg.add_argument("template")
    mg.add_argument("--game", help="game id, or 'next'")
    mg.add_argument("--player")
    mg.add_argument("--sponsor")
    mg.add_argument("--title")
    mg.add_argument("--subtitle")
    mg.add_argument("--asset", type=int, help="photo asset id to use as the background")
    mg.set_defaults(fn=cmd_make_graphic)
    mr = sub.add_parser("make-reel", help="render a branded Reel from a video asset")
    mr.add_argument("asset_id", type=int)
    mr.add_argument("--start", type=float, required=True)
    mr.add_argument("--end", type=float, required=True)
    mr.add_argument("--template", default="match_highlight")
    mr.add_argument("--title")
    mr.add_argument("--game")
    mr.add_argument("--players", help="comma separated")
    mr.add_argument("--fit", choices=["crop", "letterbox"], default="crop")
    mr.add_argument("--focus", type=float, default=0.5, help="0=left .. 1=right crop position")
    mr.add_argument("--sponsor")
    mr.set_defaults(fn=cmd_make_reel)
    sub.add_parser("status", help="list recent drafts").set_defaults(fn=cmd_status)
    cl = sub.add_parser("classify", help="dry-run the comment bot on a sample comment")
    cl.add_argument("text")
    cl.add_argument("--user", default="fan")
    cl.set_defaults(fn=cmd_classify)
    an = sub.add_parser("analyze", help="detect and score highlight candidates in a video asset")
    an.add_argument("asset_id", type=int)
    an.set_defaults(fn=cmd_analyze)
    cs = sub.add_parser("candidates", help="list highlight candidates")
    cs.add_argument("--asset", type=int)
    cs.set_defaults(fn=cmd_candidates)
    cd = sub.add_parser("candidate-draft", help="render a candidate as a Reel draft and text the approvers")
    cd.add_argument("candidate_id", type=int)
    cd.add_argument("--title")
    cd.add_argument("--fit", choices=["crop", "letterbox"], default="crop")
    cd.set_defaults(fn=cmd_candidate_draft)
    ca = sub.add_parser("calibrate", help="fit score normalisation to reference footage")
    ca.add_argument("files", nargs="+")
    ca.set_defaults(fn=cmd_calibrate)
    ev = sub.add_parser("evaluate", help="precision/recall against human-labeled highlight intervals (JSON)")
    ev.add_argument("labels")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--iou", type=float, default=0.3)
    ev.set_defaults(fn=cmd_evaluate)
    ae = sub.add_parser("ai-eval", help="score the best candidates of an asset with the multimodal model")
    ae.add_argument("asset_id", type=int)
    ae.set_defaults(fn=cmd_ai_eval)
    tr = sub.add_parser("train", help="fit/validate the approval model from human feedback")
    tr.add_argument("--no-activate", action="store_true")
    tr.set_defaults(fn=cmd_train)
    sub.add_parser("learn-report", help="rejection reasons, approval rates, engagement").set_defaults(fn=cmd_learn_report)
    sub.add_parser("fetch-metrics", help="pull Instagram insights for published posts").set_defaults(fn=cmd_fetch_metrics)
    bk = sub.add_parser("backup", help="back up the database")
    bk.add_argument("--dir", default="backups")
    bk.set_defaults(fn=cmd_backup)
    rs = sub.add_parser("restore", help="restore a SQLite backup")
    rs.add_argument("file")
    rs.set_defaults(fn=cmd_restore)
    stt = sub.add_parser("stats", help="success measures: publish rate, duplicates, approval rate, ...")
    stt.add_argument("--days", type=int, default=30)
    stt.set_defaults(fn=cmd_stats)
    sub.add_parser("check-production", help="verify security settings before going live").set_defaults(fn=cmd_check_production)
    sw = sub.add_parser("subscribe-webhooks", help="subscribe the Instagram account to webhook fields")
    sw.add_argument("--fields", default="comments")
    sw.set_defaults(fn=cmd_subscribe_webhooks)
    tc = sub.add_parser("team-check", help="which team is on screen in a time range (jersey colours from brand.yaml)")
    tc.add_argument("file")
    tc.add_argument("--start", type=float, default=0)
    tc.add_argument("--end", type=float, default=30)
    tc.add_argument("--frames", type=int, default=12)
    tc.add_argument("--colors", action="store_true", help="print dominant foreground colours instead")
    tc.add_argument("--k", type=int, default=8)
    tc.set_defaults(fn=cmd_team_check)
    er = sub.add_parser("export-review", help="cut preview clips + labels.csv for human labeling")
    er.add_argument("asset_id", type=int)
    er.add_argument("--dir", default="review")
    er.add_argument("-n", type=int, default=30)
    er.set_defaults(fn=cmd_export_review)
    il = sub.add_parser("import-labels", help="load a filled-in labels.csv")
    il.add_argument("csv")
    il.set_defaults(fn=cmd_import_labels)
    sub.add_parser("tick", help="run periodic tasks once (draft expiry...)").set_defaults(fn=cmd_tick)
    sub.add_parser("gen-secret", help="print a random secret").set_defaults(fn=cmd_gen_secret)
    return p


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
