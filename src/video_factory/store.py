"""Projects, jobs and the spending ledger, in SQLite so a crash or restart loses nothing."""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .errors import BudgetError, InputError
from .models import Brief, Project

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, updated_at REAL NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL, kind TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'queued', stage TEXT NOT NULL DEFAULT '', progress REAL NOT NULL DEFAULT 0,
  error TEXT NOT NULL DEFAULT '', args TEXT NOT NULL DEFAULT '{}', cancel INTEGER NOT NULL DEFAULT 0,
  pid INTEGER, heartbeat REAL, created_at REAL NOT NULL, finished_at REAL);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs(project_id) WHERE state IN ('queued','running');
CREATE TABLE IF NOT EXISTS spend (
  id INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL, day TEXT NOT NULL, item TEXT NOT NULL,
  reserved REAL NOT NULL, actual REAL, state TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS remote_jobs (key TEXT PRIMARY KEY, project_id TEXT NOT NULL, spend_id INTEGER,
  body TEXT NOT NULL, created_at REAL NOT NULL);
"""

PROJECT_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
STALE_SECONDS = 30
ABANDONED_SECONDS = 3600


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def new_project_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:32].strip("-") or "video"
    return f"{slug}-{secrets.token_hex(4)}"


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "factory.db"
        with self._db() as db:
            db.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    # --- projects ---------------------------------------------------------------
    def project_dir(self, project_id: str) -> Path:
        if not PROJECT_ID.match(project_id):
            raise InputError(f"There is no project called {project_id!r}.")
        path = self.data_dir / "projects" / project_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create(self, brief: Brief) -> Project:
        project = Project(id=new_project_id(brief.idea), brief=brief)
        with self._tx() as db:
            db.execute(
                "INSERT INTO projects VALUES (?,?,?)",
                (project.id, project.updated_at, project.model_dump_json()),
            )
        self.project_dir(project.id)
        return project

    def get(self, project_id: str) -> Project:
        with self._db() as db:
            row = db.execute("SELECT body FROM projects WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise InputError(f"There is no project called {project_id!r}. Use list_videos to see them.")
        return Project.model_validate_json(row["body"])

    def update(self, project_id: str, change: Callable[[Project], None]) -> Project:
        """Read, change and write in one transaction, so two processes cannot overwrite each other."""
        with self._tx() as db:
            return self._change(db, project_id, change)

    @staticmethod
    def _change(db: sqlite3.Connection, project_id: str, change: Callable[[Project], None]) -> Project:
        row = db.execute("SELECT body FROM projects WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise InputError(f"There is no project called {project_id!r}.")
        project = Project.model_validate_json(row["body"])
        change(project)
        project = Project.model_validate(project.model_dump())
        project.updated_at = time.time()
        db.execute(
            "UPDATE projects SET updated_at=?, body=? WHERE id=?",
            (project.updated_at, project.model_dump_json(), project_id),
        )
        return project

    def list(self, limit: int = 20) -> list[Project]:
        with self._db() as db:
            rows = db.execute(
                "SELECT body FROM projects ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [Project.model_validate_json(r["body"]) for r in rows]

    # --- jobs -------------------------------------------------------------------
    def enqueue(
        self, project_id: str, kind: str, args: str = "{}", change: Callable[[Project], None] | None = None
    ) -> int:
        """Queue a job. `change` is applied to the project in the same transaction."""
        self.reap()
        try:
            with self._tx() as db:
                cur = db.execute(
                    "INSERT INTO jobs(project_id,kind,args,created_at) VALUES (?,?,?,?)",
                    (project_id, kind, args, time.time()),
                )
                if change:
                    self._change(db, project_id, change)
                return int(cur.lastrowid or 0)
        except sqlite3.IntegrityError:
            raise InputError(
                "This project is already being worked on. Wait for it, or cancel it first."
            ) from None

    def claim(self, kind: str) -> dict | None:
        with self._tx() as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE state='queued' AND kind=? ORDER BY id LIMIT 1", (kind,)
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE jobs SET state='running', pid=?, heartbeat=? WHERE id=?",
                (os.getpid(), time.time(), row["id"]),
            )
            return dict(db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())

    def beat(self, job_id: int) -> bool:
        """Mark the job alive. Returns True if this process must stop: cancelled, or handed to another worker."""
        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET heartbeat=? WHERE id=? AND state='running' AND pid=?",
                (time.time(), job_id, os.getpid()),
            )
            row = db.execute("SELECT cancel, state, pid FROM jobs WHERE id=?", (job_id,)).fetchone()
        return row is None or bool(row["cancel"]) or row["state"] != "running" or row["pid"] != os.getpid()

    def set_stage(self, job_id: int, stage: str, progress: float) -> None:
        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET stage=?, progress=? WHERE id=? AND pid=?",
                (stage, max(0.0, min(1.0, progress)), job_id, os.getpid()),
            )

    def owns(self, job_id: int) -> bool:
        with self._db() as db:
            row = db.execute("SELECT state, pid FROM jobs WHERE id=?", (job_id,)).fetchone()
        return row is not None and row["state"] == "running" and row["pid"] == os.getpid()

    def finish(self, job_id: int, state: str, error: str = "") -> bool:
        """Close the job. Returns True if nobody asked to cancel it in the meantime."""
        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET state=?, error=?, finished_at=?, progress=CASE WHEN ?='done' THEN 1 ELSE progress END WHERE id=? AND pid=?",
                (state, error, time.time(), state, job_id, os.getpid()),
            )
            row = db.execute("SELECT cancel, state FROM jobs WHERE id=?", (job_id,)).fetchone()
            return row is not None and not row["cancel"] and row["state"] == state

    def request_cancel(self, project_id: str) -> bool:
        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET state='cancelled', finished_at=? WHERE project_id=? AND state='queued'",
                (time.time(), project_id),
            )
            queued = db.execute("SELECT changes()").fetchone()[0]
            db.execute("UPDATE jobs SET cancel=1 WHERE project_id=? AND state='running'", (project_id,))
            return bool(queued or db.execute("SELECT changes()").fetchone()[0])

    def reap(self) -> int:
        """Requeue jobs whose worker died. Finished pieces are on disk, so they resume."""
        count = 0
        with self._tx() as db:
            for row in db.execute("SELECT id, pid, heartbeat FROM jobs WHERE state='running'").fetchall():
                silent = time.time() - (row["heartbeat"] or 0)
                if silent > ABANDONED_SECONDS or (silent > STALE_SECONDS and not _alive(row["pid"])):
                    db.execute("UPDATE jobs SET state='queued', pid=NULL WHERE id=?", (row["id"],))
                    count += 1
        return count

    def latest_job(self, project_id: str) -> dict | None:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE project_id=? ORDER BY id DESC LIMIT 1", (project_id,)
            ).fetchone()
        return dict(row) if row else None

    def queued_kinds(self) -> dict[str, int]:
        """How many jobs of each kind are waiting."""
        with self._db() as db:
            return dict(
                db.execute("SELECT kind, COUNT(*) FROM jobs WHERE state='queued' GROUP BY kind").fetchall()
            )

    # --- spending ---------------------------------------------------------------
    def reserve(self, project_id: str, item: str, usd: float, *, project_cap: float, daily_cap: float) -> int:
        """Set money aside before buying. Raises BudgetError if a limit would be passed."""
        day = datetime.now().strftime("%Y-%m-%d")
        with self._tx() as db:
            spent = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM spend WHERE project_id=? AND state!='released'",
                (project_id,),
            ).fetchone()[0]
            today = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM spend WHERE day=? AND state!='released'",
                (day,),
            ).fetchone()[0]
            if spent + usd > project_cap + 1e-6:
                raise BudgetError(
                    f"Stopped before buying {item}: it would take this project to ${spent + usd:.2f}, above the approved ${project_cap:.2f}. Approve a higher amount to go on; finished parts are kept."
                )
            if today + usd > daily_cap + 1e-6:
                raise BudgetError(
                    f"Stopped before buying {item}: it would take today's total to ${today + usd:.2f}, above VF_MAX_DAILY_USD (${daily_cap:.2f})."
                )
            cur = db.execute(
                "INSERT INTO spend(project_id,day,item,reserved,state,created_at) VALUES (?,?,?,?,'reserved',?)",
                (project_id, day, item, usd, time.time()),
            )
            return int(cur.lastrowid or 0)

    def settle(self, spend_id: int, actual: float | None = None) -> None:
        with self._tx() as db:
            db.execute(
                "UPDATE spend SET state='spent', actual=COALESCE(?, reserved) WHERE id=?", (actual, spend_id)
            )

    def release(self, spend_id: int) -> None:
        with self._tx() as db:
            db.execute("UPDATE spend SET state='released' WHERE id=? AND state='reserved'", (spend_id,))

    def spent(self, project_id: str, item: str = "") -> float:
        with self._db() as db:
            return float(
                db.execute(
                    "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM spend WHERE project_id=? AND state!='released' AND (?='' OR item=?)",
                    (project_id, item, item),
                ).fetchone()[0]
            )

    # --- video jobs running at an outside service, so a restart re-joins instead of re-buying ---
    def remember_remote(self, key: str, project_id: str, spend_id: int, body: str) -> None:
        with self._tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO remote_jobs VALUES (?,?,?,?,?)",
                (key, project_id, spend_id, body, time.time()),
            )

    def remote(self, key: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM remote_jobs WHERE key=?", (key,)).fetchone()
        return dict(row) if row else None

    def forget_remote(self, key: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM remote_jobs WHERE key=?", (key,))
