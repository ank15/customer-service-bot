"""Customer approval: the ONLY code path that can approve an action.

This is called by the web server when the human clicks Approve/Decline. It is
deliberately NOT registered as a tool, so the model has no way to approve its
own proposal - "human in the loop" enforced by architecture, not by prompting.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from app import db


class ApprovalError(Exception):
    pass


def decide(conn: sqlite3.Connection, action_id: str, session_id: str, approve: bool) -> dict:
    action = db.get_pending_action(conn, action_id)
    if action is None or action["session_id"] != session_id:
        raise ApprovalError("Action not found for this session.")
    if action["status"] != "awaiting_customer":
        raise ApprovalError(f"Action is already {action['status']}.")
    new_status = "approved" if approve else "declined"
    with conn:
        conn.execute(
            "UPDATE pending_actions SET status = ?, decided_at = ? WHERE id = ?",
            (new_status, datetime.now(UTC).isoformat(timespec="seconds"), action_id),
        )
    return {"pending_action_id": action_id, "status": new_status}
