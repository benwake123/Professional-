"""Admin dashboard (Streamlit).  Run:  streamlit run dashboard/app.py
Log in with HH_ADMIN_TOKEN. Approvals still happen ONLY by SMS; the dashboard is for
monitoring, footage rights, picking highlight candidates and the kill switch."""
import hmac
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402  (installed with streamlit)
import streamlit as st  # noqa: E402

from hh import dashboard_data as dd  # noqa: E402
from hh import db  # noqa: E402
from hh.config import get_settings  # noqa: E402

st.set_page_config(page_title="Houston Hammers Automation", layout="wide")
settings = get_settings()


def login() -> bool:
    if st.session_state.get("ok"):
        return True
    if not settings.hh_admin_token:
        st.error("HH_ADMIN_TOKEN is not set in credentials.env, so the dashboard is locked.")
        return False
    pw = st.text_input("Admin token", type="password")
    if pw and hmac.compare_digest(pw, settings.hh_admin_token):
        st.session_state["ok"] = True
        st.rerun()
    elif pw:
        st.error("Wrong token")
    return False


def table(rows):
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if login():
    db.init_db()
    page = st.sidebar.radio("Page", ["Overview", "Drafts", "Footage & rights", "Highlight candidates", "Inbox", "Audit log", "Setup status"])
    with db.session_scope() as s:
        if page == "Overview":
            ov = dd.overview(s)
            st.title("Overview")
            if ov["kill_switch"]:
                st.error("KILL SWITCH IS ON: nothing is being published or auto-replied.")
            on = st.toggle("Emergency kill switch", value=ov["kill_switch"])
            if on != ov["kill_switch"]:
                dd.toggle_kill_switch(s, on)
                st.rerun()
            cols = st.columns(4)
            for i, (k, v) in enumerate((k, v) for k, v in ov.items() if k != "kill_switch"):
                cols[i % 4].metric(k.replace("_", " ").title(), v)
        elif page == "Drafts":
            st.title("Drafts")
            status = st.selectbox("Status", ["", "pending", "held", "approved", "publishing", "published", "rejected", "expired", "publish_failed"])
            table(dd.drafts(s, status or None))
            st.caption("Approve or reject by replying to the SMS. Nothing can be approved from this page.")
        elif page == "Footage & rights":
            st.title("Footage & rights")
            rows = dd.assets(s)
            table(rows)
            c1, c2, c3 = st.columns(3)
            aid = c1.number_input("Asset id", min_value=1, step=1)
            rights = c2.selectbox("Rights", ["cleared", "restricted", "unknown"])
            if c3.button("Set rights"):
                try:
                    dd.set_rights(s, int(aid), rights)
                    st.success("Updated")
                except ValueError as e:
                    st.error(str(e))
        elif page == "Highlight candidates":
            st.title("Highlight candidates")
            status = st.selectbox("Status", ["", "auto_draft", "shortlist", "needs_review", "skipped", "drafted"])
            table(dd.candidates(s, status or None))
            cid = st.number_input("Candidate id", min_value=1, step=1)
            if st.button("Render Reel & text approvers"):
                st.success("Queued" if dd.queue_reel(s, int(cid)) else "Already queued or not found")
        elif page == "Inbox":
            st.title("Inquiries & comments")
            box = dd.inbox(s)
            st.subheader("Open and past inquiries (answer by SMS: REPLY <id> <message>)")
            table(box["escalations"])
            st.subheader("Recent comments (shadow mode shows what the bot WOULD reply)")
            table(box["comments"])
        elif page == "Audit log":
            st.title("Audit log")
            table(dd.audit_tail(s))
        else:
            st.title("Setup status")
            table(dd.health(settings))
