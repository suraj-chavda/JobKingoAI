"""SQLite persistence layer for jobs, applications, and live activity logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from jobkingoai.config import get_app_dir
from jobkingoai.models import ApplicationRecord, JobListing


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class JobDatabase:
    """Thread-safe SQLite store for JobKingoAI."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (get_app_dir() / "jobkingoai.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                location TEXT,
                remote INTEGER DEFAULT 1,
                url TEXT,
                apply_email TEXT,
                source TEXT,
                published_at TEXT,
                salary TEXT,
                tags_json TEXT,
                description TEXT,
                match_score INTEGER DEFAULT 0,
                matched_skills_json TEXT,
                missing_skills_json TEXT,
                ai_notes TEXT,
                fetched_at TEXT
            );

            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                job_title TEXT NOT NULL,
                company TEXT NOT NULL,
                apply_email TEXT,
                apply_url TEXT,
                match_score INTEGER DEFAULT 0,
                status TEXT NOT NULL,
                resume_path TEXT,
                cover_letter TEXT,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS activity_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                category TEXT NOT NULL,
                message TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL DEFAULT 'default',
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                action TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert_jobs(self, jobs: List[JobListing]) -> None:
        now = _utc_now()
        cur = self._conn.cursor()
        for job in jobs:
            cur.execute(
                """
                INSERT INTO jobs (
                    id, title, company, location, remote, url, apply_email, source,
                    published_at, salary, tags_json, description, match_score,
                    matched_skills_json, missing_skills_json, ai_notes, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    company=excluded.company,
                    location=excluded.location,
                    remote=excluded.remote,
                    url=excluded.url,
                    apply_email=COALESCE(NULLIF(excluded.apply_email, ''), jobs.apply_email),
                    published_at=excluded.published_at,
                    salary=excluded.salary,
                    tags_json=excluded.tags_json,
                    description=excluded.description,
                    match_score=excluded.match_score,
                    matched_skills_json=excluded.matched_skills_json,
                    missing_skills_json=excluded.missing_skills_json,
                    ai_notes=COALESCE(NULLIF(excluded.ai_notes, ''), jobs.ai_notes),
                    fetched_at=excluded.fetched_at
                """,
                (
                    job.id,
                    job.title,
                    job.company,
                    job.location,
                    1 if job.remote else 0,
                    job.url,
                    job.apply_email,
                    job.source,
                    job.published_at,
                    job.salary,
                    json.dumps(job.tags),
                    job.description,
                    job.match_score,
                    json.dumps(job.matched_skills),
                    json.dumps(job.missing_skills),
                    job.ai_notes,
                    now,
                ),
            )
        self._conn.commit()

    def list_jobs(self, limit: int = 200, min_score: int = 0) -> List[JobListing]:
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT * FROM jobs
            WHERE match_score >= ?
            ORDER BY match_score DESC, fetched_at DESC
            LIMIT ?
            """,
            (min_score, limit),
        ).fetchall()
        return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobListing:
        return JobListing(
            id=row["id"],
            title=row["title"],
            company=row["company"],
            location=row["location"] or "Remote",
            remote=bool(row["remote"]),
            url=row["url"] or "",
            apply_email=row["apply_email"] or "",
            source=row["source"] or "web",
            published_at=row["published_at"] or "",
            salary=row["salary"] or "",
            tags=json.loads(row["tags_json"] or "[]"),
            description=row["description"] or "",
            match_score=int(row["match_score"] or 0),
            matched_skills=json.loads(row["matched_skills_json"] or "[]"),
            missing_skills=json.loads(row["missing_skills_json"] or "[]"),
            ai_notes=row["ai_notes"] or "",
        )

    def record_application(self, app: ApplicationRecord) -> int:
        now = _utc_now()
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO applications (
                job_id, job_title, company, apply_email, apply_url, match_score,
                status, resume_path, cover_letter, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                app.job_id,
                app.job_title,
                app.company,
                app.apply_email,
                app.apply_url,
                app.match_score,
                app.status,
                app.resume_path,
                app.cover_letter,
                app.notes,
                app.created_at or now,
                now,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def list_applications(self, limit: int = 200) -> List[ApplicationRecord]:
        cur = self._conn.cursor()
        rows = cur.execute(
            "SELECT * FROM applications ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            ApplicationRecord(
                id=r["id"],
                job_id=r["job_id"],
                job_title=r["job_title"],
                company=r["company"],
                apply_email=r["apply_email"] or "",
                apply_url=r["apply_url"] or "",
                match_score=int(r["match_score"] or 0),
                status=r["status"],
                resume_path=r["resume_path"] or "",
                cover_letter=r["cover_letter"] or "",
                notes=r["notes"] or "",
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def update_application_status(self, app_id: int, status: str, notes: str = "") -> None:
        now = _utc_now()
        cur = self._conn.cursor()
        if notes:
            cur.execute(
                "UPDATE applications SET status=?, notes=?, updated_at=? WHERE id=?",
                (status, notes, now, app_id),
            )
        else:
            cur.execute(
                "UPDATE applications SET status=?, updated_at=? WHERE id=?",
                (status, now, app_id),
            )
        self._conn.commit()

    def log_activity(self, category: str, message: str) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO activity_log (timestamp, category, message) VALUES (?, ?, ?)",
            (_utc_now(), category, message),
        )
        self._conn.commit()

    def get_recent_activity(self, limit: int = 30) -> List[Dict[str, str]]:
        cur = self._conn.cursor()
        rows = cur.execute(
            "SELECT timestamp, category, message FROM activity_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "timestamp": r["timestamp"],
                "category": r["category"],
                "message": r["message"],
            }
            for r in rows
        ]

    def get_stats(self) -> Dict[str, int]:
        cur = self._conn.cursor()
        total_jobs = cur.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        high_match = cur.execute("SELECT COUNT(*) FROM jobs WHERE match_score >= 70").fetchone()[0]
        total_apps = cur.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        emailed = cur.execute(
            "SELECT COUNT(*) FROM applications WHERE status IN ('Emailed', 'Applied')"
        ).fetchone()[0]
        interviews = cur.execute(
            "SELECT COUNT(*) FROM applications WHERE status = 'Interview'"
        ).fetchone()[0]
        return {
            "total_jobs": int(total_jobs),
            "high_match": int(high_match),
            "total_apps": int(total_apps),
            "emailed": int(emailed),
            "interviews": int(interviews),
        }

    def add_chat_message(
        self,
        role: str,
        content: str,
        action: str = "",
        session_id: str = "default",
    ) -> int:
        """Persist a chat turn (user or assistant) to SQLite."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, action, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, action, _utc_now()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_chat_history(
        self,
        limit: int = 20,
        session_id: str = "default",
    ) -> List[Dict[str, str]]:
        """Return recent chat messages in chronological order."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT role, content, action, created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "action": r["action"] or "",
                "created_at": r["created_at"],
            }
            for r in reversed(rows)
        ]

    def clear_chat_history(self, session_id: str = "default") -> None:
        """Clear stored chat history for a session."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
        self._conn.commit()
