# Houston Hammers - Content Intelligence & Automation

Turns uploaded media into branded Instagram content, gets two-person approval by
SMS, publishes, answers fan questions and routes commercial inquiries to staff.
Built from `HH_Automation_Plan.md`. (Website work is out of scope for now.)

## Quick start

```bash
cd "Houston Hammers"
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m hh init            # creates credentials.env (git-ignored)
# ...edit credentials.env as the team gives you access...
.venv/bin/python -m hh preflight       # what is still blank?
.venv/bin/python -m hh preflight --live  # do the real accounts respond?
.venv/bin/python -m hh initdb
.venv/bin/python -m hh serve
.venv/bin/pytest
```

## Where do the logins go?

**`credentials.env`** is the single file for every account, login, key and ID.
It is created from `credentials.env.example`, is git-ignored and every field may
stay blank until you have it. Each feature switches on when its section is
complete. Non-secret tuning (thresholds, expiry hours...) lives in
`config/settings.yaml`.

## Release plan (one commit per week of the roadmap)

Each commit is a self-contained, tested, deployable increment. Deploy any commit
by checking it out; `python -m hh initdb` adds the tables it needs.

| Commit | What it adds |
|---|---|
| Week 1 | Foundation, credentials file, preflight checker, DB core, audit log, kill switch, admin API |
| Week 2 | Drive ingestion, media storage, durable job queue, team knowledge DB (Sheets sync) |
| Week 3 | Approval state machine, Twilio SMS approval |
| Week 4 | Instagram publishing, scheduler, publish worker |
| Week 5 | Branded templates, rendering, captions |
| Week 6 | Comment webhooks, FAQ answers, escalation |
| Week 7 | Rule-based highlight detection and scoring |
| Week 8 | AI / hybrid scoring, learning from feedback |
| Week 9 | Admin dashboard, optional DM module |
| Week 10 | Security hardening, deployment, handover docs |

## Week 1 contents

- `hh/config.py` - loads `credentials.env` + `config/settings.yaml`; declares
  which credentials each feature needs.
- `hh/preflight.py` - missing-credential report and live account checks
  (Twilio, Instagram).
- `hh/models.py`, `hh/db.py` - SQLAlchemy core (SQLite dev, PostgreSQL prod).
- `hh/flags.py` - emergency kill switch (`POST /admin/kill-switch/on`).
- `hh/api/app.py` - FastAPI backend: `/healthz`, admin endpoints
  (header `X-Admin-Token`).

## Week 2 contents (Drive ingestion, storage, knowledge DB)

- `hh/drive.py`, `hh/ingest.py` - walks the Shared Drive (read-only), downloads
  new/changed files, validates format + magic bytes, deduplicates by SHA-256,
  categorizes by folder (`Incoming Content/<Match Footage|Practice|Photos|...>`),
  reads optional filename metadata (`2026-03-14_vs_Dallas.mp4`), syncs
  `Brand Assets`. Originals in Drive are never modified. Rights default to
  `unknown` and must be marked `cleared` before use (`python -m hh asset-rights ID cleared`).
- `hh/storage.py` - local disk or S3-compatible bucket.
- `hh/jobs.py` - durable DB-backed job queue with retry/backoff (no Redis).
- `hh/knowledge.py` - Google Sheet tabs `Games`, `Players`, `Sponsors`, `FAQs`
  synced into verified tables, with FAQ freshness rules.

Run daily (cron / Cloud Scheduler):

```bash
python -m hh ingest && python -m hh sync-sheets && python -m hh worker --once
```

Credentials needed: the `Google` section of `credentials.env`. Share the Shared
Drive and the Sheet with the service account's email address.

## Week 3 contents (approval state machine, SMS)

- `hh/approvals.py` - both approvers must approve; any REJECT is final; no reply
  by expiry means never published; HOLD pauses; EDIT makes a new revision and
  voids earlier approvals. State changes are atomic conditional updates (no
  double-wins on simultaneous replies). Rejected drafts have generated media and
  caption purged (originals and decision metadata kept).
- `hh/sms.py`, `hh/sms_router.py`, `hh/api/sms_webhook.py` - Twilio over plain
  HTTPS, signature-validated webhook (`POST /webhooks/twilio/sms`), duplicate
  delivery protection, sender allow-list (unknown numbers get no reply).
- Secure expiring preview links: `/preview/<id>/<token>`.
- `hh/scheduler.py` - periodic tasks (draft expiry), run by `python -m hh worker`.

Twilio setup: set the number's incoming-message webhook to
`<HH_PUBLIC_BASE_URL>/webhooks/twilio/sms` (HTTP POST). Register the sender
(A2P 10DLC or toll-free verification) before production use.

First demonstration (manual clip -> two approvals):

```bash
python -m hh ingest && python -m hh worker --once
python -m hh asset-rights 1 cleared
python -m hh draft-from-asset 1 --caption "Rally of the night!"
python -m hh worker          # keep running to expire stale drafts
```

## Week 4 contents (Instagram publishing)

- `hh/instagram.py` - official Instagram Graph API client (Instagram Login or
  Facebook Login): images, Reels, carousels, container status, token refresh.
- `hh/publisher.py` - the **only** path to Instagram. A deterministic gate
  re-verifies two valid approvals, footage rights, caption/media rules, sponsor
  disclosure, daily cap, account config and the kill switch before every
  publish. Idempotent steps: container id is saved before anything else, and
  uncertain outcomes are reconciled against Instagram (never blindly retried), so
  duplicates cannot occur. Transient errors back off and retry; permanent ones
  text the approvers + staff, who can reply `RETRY <id>`.
- Media reaches Instagram through short-lived signed URLs (`/media/...` for local
  storage, pre-signed URLs for S3), so your storage never has to be public.
- Weekly token refresh (stored encrypted in the DB; needs `HH_SECRET_KEY`).
- `db.init_db()` now also adds new columns, so deploying a later weekly commit
  over an existing database is safe (additive only).
- Scheduling: set `scheduled_for` on a draft; the worker publishes when due.

Meta setup you will need before `preflight --live` passes: a Business/Creator
Instagram account, a team-owned Meta developer app with
`instagram_business_basic` + `instagram_business_content_publish`, and a
long-lived token placed in `credentials.env`.

## Week 5 contents (templates, rendering, captions)

- `config/brand.yaml` - brand rules (colours, logo/font filenames from Drive
  `Brand Assets`, hashtags, tone, optional caption overrides). **Replace the
  placeholder colours** once the team supplies them.
- `hh/templates.py` - match highlight, game day, match result, player spotlight,
  sponsor spotlight, training day, behind the scenes, ticket promo. Captions are
  built from verified Sheet data; sponsor posts always include the disclosure.
- `hh/render/graphics.py` - Pillow cards (1080x1350 JPEG) and Reel overlays.
- `hh/render/video.py` - FFmpeg Reels (1080x1920, H.264/AAC, loudness
  normalised, fades, pre/post roll, 15-30 s target, 60 s hard cap). `--fit crop`
  with a `--focus` position, or `--fit letterbox` (blurred background) when
  cropping would lose the action. Uses system FFmpeg or the bundled one.
- `hh/ai.py` - optional OpenAI/Gemini caption polish. The model only rewrites
  trusted structured text; output is rejected unless every required fact is kept
  and no new links/@mentions appear. Every call is logged with cost and capped by
  `AI_MONTHLY_BUDGET_USD`. Pricing numbers in `config/settings.yaml` are
  placeholders to update.
- `hh/pipeline.py` - facts -> caption -> render -> draft -> SMS to approvers.
  Opt-in automatic game-day / result graphics (`auto_drafts` in settings.yaml).

```bash
python -m hh make-graphic game_day --game next
python -m hh make-graphic player_spotlight --player "Sam Lee"
python -m hh make-graphic sponsor_spotlight --sponsor Acme --title "Season opener"
python -m hh make-reel 1 --start 12.5 --end 35 --players "Sam Lee" --fit crop --focus 0.4
python -m hh status
```

Not included yet: automatic subtitles from speech-to-text and intro/outro bumpers.

## Week 6 contents (comments, FAQ answers, escalation)

- `POST /webhooks/meta` (+ `GET` verification handshake) - signature-verified
  (`X-Hub-Signature-256`), de-duplicated, queued. In the Meta app, subscribe the
  Instagram object to the **comments** field with callback
  `<HH_PUBLIC_BASE_URL>/webhooks/meta` and the `META_WEBHOOK_VERIFY_TOKEN`.
- `hh/classifier.py` - rules for sensitive categories (sponsorship, partnership,
  media, complaint, injury, controversy, refund), spam, FAQ keywords. Optional LLM
  second opinion may only agree or veto; comments are passed as quoted data.
- `hh/comments.py` - auto-reply **only** for FAQ intents with fresh verified data,
  confidence >= 0.90, no sensitive category, top-level comment, under the hourly
  cap, kill switch off. Answers use placeholders filled from the Games table
  (`{next_game_date}`, `{next_game_time}`, `{next_game_opponent}`,
  `{next_game_venue}`, `{ticket_url}`, `{team}`); missing/stale data escalates.
  **Default mode is `shadow`**: it records the reply it would send and sends
  nothing. Review with `GET /admin/comments?status=shadow_replied`, then set
  `comments: {mode: live}` in `config/settings.yaml`. Spam is flagged, never deleted.
- Escalation by SMS to `ESCALATION_PHONES`: `HH inquiry #2081 ...`. Staff reply
  `REPLY 2081 <message>` (posted verbatim, first responder wins, others are told),
  `IGNORE 2081`, `INBOX`. Unanswered inquiries get reminders.
- `python -m hh classify "When is the next game?"` dry-runs the bot.

FAQ placeholders and `Verified`/`Max Age Days` columns in the FAQs Sheet tab control
whether an answer may be used automatically.

## Week 7 contents (rule-based highlight detection)

No AI and no agent: deterministic signal processing with **FFmpeg + NumPy**
(instead of OpenCV/librosa/PySceneDetect, so nothing extra to install).

- `hh/highlights/features.py` - streams video at 4 fps / 160x90 (scene cuts from
  histogram change, local-vs-global motion so camera shake is not "action",
  phase-correlation stability, sharpness, exposure, activity-centre framing) and
  audio (loudness, paddle-hit transients 1.5-6 kHz, clipping).
- `hh/highlights/detect.py` - rallies from hit clusters, windows with pre/post
  roll that never cross a scene cut, length limits, overlap suppression
  (IoU > 0.3), diversity selection.
- `hh/highlights/scoring.py` - `S_rules = 0.20A + 0.20M + 0.20Q + 0.30R + 0.10C`,
  `Q = 0.30 sharpness + 0.25 stability + 0.20 exposure + 0.15 framing + 0.10 audio`,
  each normalised to 0-100 by `config/calibration.json`. Weights are proposed
  starting values, not trained coefficients.
- Status rules: >= 80 `auto_draft`, 65-79 `shortlist`, < 65 `skipped`. Missing
  rights, low confidence, unusable framing or no audio go to `needs_review`
  regardless of score. Nothing is ever published without the approval flow.
- Uploads of Match Footage/Practice video are analysed automatically by the worker.
  Set `highlights: {auto_draft: true}` to also render Reels for top diverse clips.

```bash
python -m hh analyze 1                      # detect + score + store candidates
python -m hh candidates --asset 1
python -m hh candidate-draft 3              # render candidate 3 and text the approvers
python -m hh calibrate ref1.mp4 ref2.mp4    # fit normalisation to your own footage
python -m hh evaluate labels.json -k 5      # precision@k / recall vs human highlights
```

`labels.json`: `{"1": [[start, end], ...]}` - intervals a human calls highlights.
Build a labeled validation set from a few whole matches before trusting scores.
Known limits: hit/rally length are proxies for quality, crowd noise can be
unrelated to play, and the thresholds need tuning on real footage.

## Week 8 contents (AI / hybrid scoring, learning from feedback)

- `hh/highlights/ai_eval.py` - the best rule-ranked clips (default top 10, only for
  footage with **cleared rights**) are sent to a multimodal model as 8 sampled
  frames. Rubric: `S_AI = 0.30 significance + 0.25 appeal + 0.20 story + 0.15 brand
  + 0.10 technical`; `Hybrid = 0.40 S_rules + 0.60 S_AI` (example 83.5 / 90 -> 87.4).
  Sponsorship footage uses a separate rubric (compliance, brand, visibility,
  usability). Output is schema-validated; invalid output keeps the rules score;
  AI confidence < 0.6 forces human review; model text is never used in captions;
  spend is logged and capped by `AI_MONTHLY_BUDGET_USD`.
- `hh/learning.py` - labels only from human verdicts (approved/published = 1,
  rejected = 0; expired/held/never-drafted are *not* labeled). NumPy logistic
  regression, split by whole matches in time order, reports AUC, Brier, log-loss,
  precision/recall@k, lift and a calibration table, and compares with random
  forest / gradient boosting when scikit-learn is installed. A model is activated
  only if it beats the baseline on held-out matches, and only re-orders candidates
  when `learning: {use_model: true}`; thresholds and approvals are never bypassed.
- `hh/metrics.py` - Instagram insights at 24h/72h, engagement per reach, grouped by
  template/format with a small-sample warning (needs `instagram_business_manage_insights`).

```bash
python -m hh ai-eval 1       # score an asset's top clips with the model
python -m hh train           # needs >= 30 reviewed clips from >= 2 matches
python -m hh learn-report    # rejection reasons, approval rates, engagement
python -m hh fetch-metrics
```

## Week 9 contents (dashboard, optional DM module)

- `dashboard/app.py` (Streamlit, `pip install streamlit`; run `streamlit run dashboard/app.py`)
  - token login with `HH_ADMIN_TOKEN` (locked if unset). Pages: overview with the
  **kill switch**, drafts, footage & rights (mark `cleared`/`restricted`), highlight
  candidates (render a Reel and text the approvers), inbox (inquiries + what the
  comment bot *would* reply in shadow mode), audit log, setup status. Approvals are
  intentionally **not** possible from the dashboard; they stay on SMS.
- `hh/dm.py` - optional, **off by default** (`dm: {enabled: true}` in
  `config/settings.yaml`, needs `instagram_business_manage_messages` and the
  `messages` webhook field). User-initiated only; same classifier, shadow mode and
  sensitive-topic rules as comments; staff `REPLY <id>` is checked against the
  24 h response window at send time; SMS shows `user...1234`, not names; message
  text is erased after 30 days.

## Week 10 contents (security, deployment, handover)

- `hh/hardening.py` - log redaction (tokens, secrets, phone numbers; httpx URL logging silenced because
  it would print `access_token=`), rate limiting (admin brute-force protection), security headers, API docs
  disabled in production, startup refusal in production when secrets/HTTPS/approvers are missing.
  `python -m hh check-production` lists what to fix before going live.
- `hh/backup.py` - `python -m hh backup` / `restore` (SQLite online backup with integrity check; `pg_dump` for PostgreSQL).
- Retention: SMS bodies 90 days, finished jobs 30 days, DM text 30 days; originals and decisions kept.
- `python -m hh stats` - publish success rate, duplicate posts, approval rate, time to decision, auto-reply counts.
- `Dockerfile` (non-root, healthcheck), `docker-compose.yml` (web + worker + ingest + Postgres).
- Docs: [docs/ACCESS_CHECKLIST.md](docs/ACCESS_CHECKLIST.md) (what to request, where it goes),
  [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/GO_LIVE_CHECKLIST.md](docs/GO_LIVE_CHECKLIST.md),
  [docs/HANDOVER.md](docs/HANDOVER.md).
