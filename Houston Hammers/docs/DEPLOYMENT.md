# Deployment

Three long-running processes share one database and one storage bucket:

| Process | Command | Purpose |
|---|---|---|
| web | `python -m hh serve` | webhooks (Twilio, Meta), preview links, admin API |
| worker | `python -m hh worker` | jobs: render, analyse, process comments; expiry, publishing, token refresh |
| scheduler | cron / Cloud Scheduler | daily `python -m hh ingest && python -m hh sync-sheets` |
| dashboard (optional) | `streamlit run dashboard/app.py` | admin UI, put behind HTTPS |

The web and worker processes MUST use the same `DATABASE_URL` and storage.

## Option A - Docker Compose on a small VM (simplest)
1. `cp credentials.env.example credentials.env` and fill it in (see ACCESS_CHECKLIST.md).
2. Put the service-account JSON on the VM and set `GOOGLE_SERVICE_ACCOUNT_FILE` to its in-container path (mount it read-only).
3. Terminate HTTPS in front (Caddy / nginx / Cloudflare) and set `HH_PUBLIC_BASE_URL=https://your-domain`.
4. `docker compose up -d`, then `docker compose run --rm web python -m hh check-production` and `... preflight --live`.

## Option B - Cloud Run + Cloud SQL + a bucket
Deploy the same image twice (web: default command; worker: `python -m hh worker`, min instances 1, CPU always allocated).
Use Cloud SQL PostgreSQL, an S3-compatible bucket (`STORAGE_BACKEND=s3`; private is fine, signed URLs are used) and
Secret Manager for the credentials values. Use Cloud Scheduler to run the daily ingest job.

## Upgrading between weekly commits
`git checkout <commit>` then restart web + worker. `init_db()` runs at startup and **adds** any new tables/columns
(additive only, never drops). Take `python -m hh backup` first.

## Not verified here
PostgreSQL and S3 code paths use standard SQLAlchemy/boto3 calls but were not exercised against live services in
development (tests run on SQLite and local storage). Run the go-live checklist against staging first.
