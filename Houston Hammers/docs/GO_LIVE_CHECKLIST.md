# Go-live checklist (run on staging, then production)

0. `python -m hh check-production` passes; `python -m hh preflight --live` is all `[ OK ]`.
1. **Week 1 test**: Instagram test publish (draft-from-asset, 2 approvals) and a comment reply; two-way SMS from both approvers.
2. Publishing path: approve -> post appears once, link texted. Re-text `APPROVE` after publishing: "already published".
3. Negative paths (each must behave as stated):
   - REJECT: draft rejected, media purged, never published.
   - Expiry: no reply within `approval.expiry_hours` -> expired, both texted.
   - EDIT after one approval: earlier approval no longer counts.
   - Twilio retry (same MessageSid): processed once.
   - Both approvers reply at the same moment: exactly one final outcome.
   - Wrong sender number: silently ignored.
   - Failed upload / expired token: staff alerted, `RETRY <id>` works after fixing.
   - Stale FAQ (Verified older than Max Age Days): escalated, not auto-answered.
   - Kill switch ON (dashboard or `POST /admin/kill-switch/on`): nothing publishes, no auto-replies.
4. **Comments stay in shadow mode** (default) for at least two weeks. Review `GET /admin/comments?status=shadow_replied`;
   count wrong ones. Only when incorrect replies are ~0 set `comments: {mode: live}`.
5. Sponsored posts: disclosure present or publishing is refused.
6. Rights: clips from footage not marked `cleared` are never rendered/published.
7. Backups: `python -m hh backup` and a trial restore on a copy.
8. Monitor `python -m hh stats` weekly: publish success, duplicates (must be 0), approval rate, shadow-reply accuracy.
