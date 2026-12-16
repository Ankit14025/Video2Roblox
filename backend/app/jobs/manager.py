"""Background job manager for VIDEO2ROBLOX AI."""

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from app.models.schemas import JobState, JobStatus, utc_now_iso

logger = logging.getLogger(__name__)


class JobManager:
    """Manages background processing jobs with persisted status on disk."""

    def __init__(self, projects_dir: Path, max_workers: int = 2) -> None:
        self.projects_dir = projects_dir
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="v2r-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, JobStatus] = {}

    def _job_file(self, project_id: str, job_id: str) -> Path:
        return self.projects_dir / project_id / f"job_{job_id}.json"

    def _persist(self, job: JobStatus) -> None:
        path = self._job_file(job.project_id, job.job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

    def create_job(self, project_id: str) -> JobStatus:
        job_id = uuid.uuid4().hex[:12]
        job = JobStatus(job_id=job_id, project_id=project_id)
        with self._lock:
            self._jobs[job_id] = job
            self._persist(job)
        return job

    def update_job(
        self,
        job_id: str,
        *,
        status: JobState | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
    ) -> JobStatus:
        with self._lock:
            job = self._jobs[job_id]
            if status is not None:
                job.status = status
            if stage is not None:
                job.stage = stage
            if progress is not None:
                job.progress = round(min(100.0, max(0.0, progress)), 2)
            if message is not None:
                job.message = message
            if error is not None:
                job.error = error
            job.updated_at = utc_now_iso()
            self._persist(job)
            return job.model_copy()

    def get_job(self, job_id: str) -> JobStatus | None:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id].model_copy()

        # Fallback to disk lookup if server restarted
        for job_path in self.projects_dir.glob(f"*/job_{job_id}.json"):
            data = json.loads(job_path.read_text(encoding="utf-8"))
            return JobStatus.model_validate(data)
        return None

    def submit(
        self,
        project_id: str,
        fn: Callable[[str, Callable[..., JobStatus]], None],
    ) -> JobStatus:
        job = self.create_job(project_id)

        def _runner() -> None:
            try:
                self.update_job(
                    job.job_id,
                    status=JobState.RUNNING,
                    stage="starting",
                    progress=5.0,
                    message="Starting video intelligence pipeline",
                )
                fn(job.job_id, self.update_job)
                self.update_job(
                    job.job_id,
                    status=JobState.COMPLETED,
                    stage="completed",
                    progress=100.0,
                    message="Milestone 1 analysis completed",
                )
            except Exception as exc:
                logger.exception("Job %s failed: %s", job.job_id, exc)
                self.update_job(
                    job.job_id,
                    status=JobState.FAILED,
                    stage="failed",
                    message="Processing failed",
                    error=str(exc),
                )

        self._executor.submit(_runner)
        return job
