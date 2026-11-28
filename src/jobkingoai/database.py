"""SQLite persistence layer for jobs, applications, and live activity logs."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from jobkingoai.config import get_app_dir
from jobkingoai.models import ApplicationRecord, JobListing

CURRENT_SCHEMA_VERSION = 3


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class JobDatabase:
    """Thread-safe SQLite store for JobKingoAI."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (get_app_dir() / "jobkingoai.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = self._connect_with_recovery()
        self._init_schema()

    def _connect_with_recovery(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            check = conn.execute("PRAGMA quick_check").fetchone()
            if not check or str(check[0]).lower() != "ok":
                raise sqlite3.DatabaseError("SQLite quick_check failed")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except sqlite3.DatabaseError:
            conn.close()
            backup = self.db_path.with_suffix(f".db.corrupt.{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            if self.db_path.exists():
                self.db_path.rename(backup)
            fresh = sqlite3.connect(str(self.db_path), check_same_thread=False)
            fresh.row_factory = sqlite3.Row
            fresh.execute("PRAGMA journal_mode=WAL")
            fresh.execute("PRAGMA synchronous=NORMAL")
            return fresh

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

            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()
        self._apply_migrations()

    def _column_exists(self, table: str, column: str) -> bool:
        cols = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return any(c["name"] == column for c in cols)

    def _apply_migrations(self) -> None:
        cur = self._conn.cursor()
        row = cur.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
        current = int(row[0] or 0)
        now = _utc_now()

        if current < 1:
            cur.execute("INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (1, ?)", (now,))
        if current < 2:
            if not self._column_exists("jobs", "normalized_key"):
                cur.execute("ALTER TABLE jobs ADD COLUMN normalized_key TEXT DEFAULT ''")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_norm_key ON jobs(normalized_key)")
            cur.execute("INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (2, ?)", (now,))
        if current < 3:
            if not self._column_exists("applications", "follow_up_at"):
                cur.execute("ALTER TABLE applications ADD COLUMN follow_up_at TEXT DEFAULT ''")
            if not self._column_exists("applications", "follow_up_count"):
                cur.execute("ALTER TABLE applications ADD COLUMN follow_up_count INTEGER DEFAULT 0")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS interview_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    job_title TEXT NOT NULL,
                    company TEXT NOT NULL,
                    notes_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute("INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (3, ?)", (now,))
        self._conn.commit()

    def get_schema_version(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
        return int(row[0] or 0)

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
                    matched_skills_json, missing_skills_json, ai_notes, normalized_key, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    normalized_key=COALESCE(NULLIF(excluded.normalized_key, ''), jobs.normalized_key),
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
                    job.normalized_key,
                    now,
                ),
            )
        self._conn.commit()

    def list_jobs(self, limit: int = 200, min_score: int = 0) -> List[JobListing]:
        with self._lock:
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
            normalized_key=row["normalized_key"] or "" if "normalized_key" in row.keys() else "",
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
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT * FROM applications ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_app(r) for r in rows]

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
        with self._lock:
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
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def clear_jobs(self) -> int:
        """Delete all cached jobs and return count removed."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM jobs")
            self._conn.commit()
            return int(cur.rowcount or 0)

    def clear_applications(self) -> int:
        """Delete all recorded applications and interview sessions."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM applications")
            self._conn.execute("DELETE FROM interview_sessions")
            self._conn.commit()
            return int(cur.rowcount or 0)

    def clear_all_data(self) -> None:
        """Reset jobs, applications, interview sessions, chat history, and activity logs."""
        with self._lock:
            for tbl in ("jobs", "applications", "interview_sessions", "chat_messages", "activity_log"):
                self._conn.execute(f"DELETE FROM {tbl}")
            self._conn.commit()

    def has_applied(
        self,
        job_id: str = "",
        apply_email: str = "",
        company: str = "",
        title: str = "",
    ) -> Optional[ApplicationRecord]:
        """Return existing active application if this job/company+role was already applied to."""
        cur = self._conn.cursor()
        inactive = ("Failed", "Blocked", "Cancelled")
        placeholders = ",".join("?" for _ in inactive)

        if job_id.strip():
            row = cur.execute(
                f"SELECT * FROM applications WHERE job_id = ? AND status NOT IN ({placeholders}) ORDER BY id DESC LIMIT 1",
                (job_id.strip(), *inactive),
            ).fetchone()
            if row:
                return self._row_to_app(row)

        if company.strip() and title.strip():
            row = cur.execute(
                f"SELECT * FROM applications WHERE lower(company) = ? AND lower(job_title) = ? AND status NOT IN ({placeholders}) ORDER BY id DESC LIMIT 1",
                (company.strip().lower(), title.strip().lower(), *inactive),
            ).fetchone()
            if row:
                return self._row_to_app(row)

        if apply_email.strip() and title.strip():
            row = cur.execute(
                f"SELECT * FROM applications WHERE lower(apply_email) = ? AND lower(job_title) = ? AND status NOT IN ({placeholders}) ORDER BY id DESC LIMIT 1",
                (apply_email.strip().lower(), title.strip().lower(), *inactive),
            ).fetchone()
            if row:
                return self._row_to_app(row)
        return None

    @staticmethod
    def _row_to_app(r: sqlite3.Row) -> ApplicationRecord:
        return ApplicationRecord(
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

    def list_followup_candidates(self, days_old: int = 5) -> List[ApplicationRecord]:
        """Return emailed/applied applications older than days_old (or all emailed when days_old=0)."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days_old)).strftime("%Y-%m-%d %H:%M:%S UTC")
        rows = self._conn.execute(
            """
            SELECT * FROM applications
            WHERE status IN ('Emailed', 'Applied')
              AND COALESCE(apply_email, '') != ''
              AND created_at <= ?
            ORDER BY id ASC
            """,
            (cutoff,),
        ).fetchall()
        return [self._row_to_app(r) for r in rows]

    def mark_followup_sent(self, app_id: int, note: str = "") -> None:
        now = _utc_now()
        self._conn.execute(
            """
            UPDATE applications
            SET follow_up_at = ?,
                follow_up_count = COALESCE(follow_up_count, 0) + 1,
                notes = CASE WHEN ? != '' THEN ? ELSE notes END,
                updated_at = ?
            WHERE id = ?
            """,
            (now, note, note, now, app_id),
        )
        self._conn.commit()

    def save_interview_session(
        self,
        job_id: str,
        job_title: str,
        company: str,
        notes: Dict[str, Any],
    ) -> int:
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO interview_sessions (job_id, job_title, company, notes_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (job_id, job_title, company, json.dumps(notes, ensure_ascii=False), _utc_now()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def list_interview_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM interview_sessions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "job_id": r["job_id"],
                "job_title": r["job_title"],
                "company": r["company"],
                "notes": json.loads(r["notes_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_analytics(self) -> Dict[str, Any]:
        """Compute comprehensive job search and application pipeline analytics."""
        with self._lock:
            cur = self._conn.cursor()
            stats = self.get_stats()
            rows = cur.execute("SELECT status, COUNT(*) as cnt FROM applications GROUP BY status").fetchall()
            status_counts: Dict[str, int] = {r["status"]: int(r["cnt"]) for r in rows}

            avg_row = cur.execute("SELECT COALESCE(AVG(match_score), 0) FROM applications").fetchone()
            avg_score = round(float(avg_row[0] or 0), 1)

            sent_total = sum(status_counts.get(s, 0) for s in ("Emailed", "Applied", "Interview", "Offer", "Rejected"))
            interviews = status_counts.get("Interview", 0)
            offers = status_counts.get("Offer", 0)
            responses = interviews + offers + status_counts.get("Rejected", 0)

            skill_counts: Dict[str, int] = {}
            for r in cur.execute("SELECT matched_skills_json FROM jobs WHERE match_score >= 60 LIMIT 200").fetchall():
                for sk in json.loads(r["matched_skills_json"] or "[]"):
                    skill_counts[sk] = skill_counts.get(sk, 0) + 1
            top_skills = [k for k, _ in sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:8]]

            return {
                **stats,
                "status_counts": status_counts,
                "avg_applied_match_score": avg_score,
                "sent_total": sent_total,
                "offers": offers,
                "response_rate_pct": round((responses / sent_total) * 100, 1) if sent_total else 0.0,
                "interview_rate_pct": round((interviews / sent_total) * 100, 1) if sent_total else 0.0,
                "top_matched_skills": top_skills,
                "schema_version": self.get_schema_version(),
            }
