# Handover and operations runbook

## What runs where
`web` receives Twilio/Meta webhooks and serves previews; `worker` renders media, analyses footage, processes comments,
expires drafts, publishes and refreshes tokens; a daily job ingests Drive and syncs the Sheet.

## Day-to-day (non-technical)
- Upload footage to *Incoming Content/<category>* in the Shared Drive. Name files `2026-03-14_vs_Dallas.mp4` if you can.
- Mark footage rights as `cleared` (dashboard -> Footage & rights). Nothing is used otherwise.
- Update the Google Sheet (Games, Players, Sponsors, FAQs). FAQ answers need a recent `Verified` date to be used automatically.
- Approve or reject drafts by text: `APPROVE 1042`, `REJECT 1042 too dark`, `HOLD 1042`, `EDIT 1042 new caption`, `STATUS`.
- Answer inquiries: `REPLY 2081 your message` (public if it came from a comment) or `IGNORE 2081`.

## Emergency
Kill switch: dashboard toggle, or `curl -X POST -H "X-Admin-Token: $HH_ADMIN_TOKEN" $BASE/admin/kill-switch/on`.
It stops publishing and automatic replies immediately; approvals and staff replies still work.

## Rotating / revoking
- New secret: `python -m hh gen-secret`; update `credentials.env` (or the secret manager) and restart.
  Changing `HH_SECRET_KEY` invalidates the encrypted stored Instagram token: put a fresh `INSTAGRAM_ACCESS_TOKEN` in the file.
- Staff leaving: remove their number from `APPROVER_*` / `ESCALATION_PHONES`, remove Drive/Meta/Twilio/GitHub access, rotate
  `HH_ADMIN_TOKEN`.
- Instagram token problems: the system texts staff; re-authorise via the app's OAuth flow and update `INSTAGRAM_ACCESS_TOKEN`.

## Data
Originals are never modified or deleted. Rejected drafts lose their generated media and caption. SMS bodies are erased after
90 days, DM text after 30. Backups: `python -m hh backup --dir backups`.

## Tuning (no code changes)
`config/settings.yaml` (approval hours, thresholds, comment mode, auto drafts, DM), `config/brand.yaml` (look and wording),
`config/calibration.json` (score normalisation, via `python -m hh calibrate`).

## Troubleshooting
`python -m hh preflight --live` first. `python -m hh status` lists drafts. Failed jobs: dashboard Overview ("jobs failed") or
the `jobs` table `last_error`. Logs redact tokens and phone numbers.
