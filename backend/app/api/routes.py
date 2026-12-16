"""API route handlers for project upload, job status, and Milestone 1 manifests."""

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.models.schemas import (
    CharacterAppearanceReport,
    CharacterDatabase,
    CharacterGenerationReport,
    EnvironmentReconstructionReport,
    JobStatus,
    ProjectCreateResponse,
    ProjectManifest,
)
from app.pipeline.milestone1 import run_milestone1_pipeline
from app.pipeline.milestone3 import run_milestone3_pipeline
from app.pipeline.phase2a import run_phase2a_pipeline
from app.pipeline.phase2b import run_phase2b_pipeline
from app.pipeline.phase2c import run_phase2c_pipeline

router = APIRouter(prefix="/api", tags=["projects"])

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: str | None) -> str:
    base = Path(filename or "upload.mp4").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.mp4"


@router.post("/projects/upload", response_model=ProjectCreateResponse)
async def upload_video_project(
    request: Request,
    file: UploadFile = File(...),
) -> ProjectCreateResponse:
    """Upload an MP4 or MOV video, preserve the original file, and start Milestone 1 analysis."""
    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed formats: {sorted(settings.allowed_extensions)}",
        )

    project_id = uuid.uuid4().hex[:12]
    project_dir = settings.projects_dir / project_id
    original_dir = project_dir / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    original_path = original_dir / safe_name

    total_bytes = 0
    try:
        with original_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {settings.max_upload_bytes // (1024 * 1024)} MB",
                    )
                out_f.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty")
    except Exception:
        shutil.rmtree(project_dir, ignore_errors=True)
        raise
    finally:
        await file.close()

    job_manager = request.app.state.job_manager

    def _run(job_id: str, progress_cb: Any) -> None:
        run_milestone1_pipeline(
            project_id=project_id,
            video_path=original_path,
            project_dir=project_dir,
            job_id=job_id,
            progress_cb=progress_cb,
        )

    job = job_manager.submit(project_id, _run)
    return ProjectCreateResponse(
        project_id=project_id,
        job_id=job.job_id,
        status=job.status,
        original_video_path=str(original_path),
    )


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(request: Request, job_id: str) -> JobStatus:
    """Retrieve live status and progress for a background job."""
    job = request.app.state.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@router.get("/projects")
async def list_projects() -> list[dict[str, Any]]:
    """List all projects in the workspace with summary metadata."""
    if not settings.projects_dir.exists():
        return []

    summaries: list[dict[str, Any]] = []
    for proj_dir in sorted(settings.projects_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not proj_dir.is_dir():
            continue
        manifest_path = proj_dir / "manifest.json"
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            summaries.append(
                {
                    "project_id": data.get("project_id", proj_dir.name),
                    "created_at": data.get("created_at"),
                    "filename": data.get("metadata", {}).get("filename"),
                    "duration_sec": data.get("metadata", {}).get("duration_sec"),
                    "total_scenes": data.get("total_scenes", 0),
                    "status": "completed",
                }
            )
        else:
            summaries.append(
                {
                    "project_id": proj_dir.name,
                    "status": "processing_or_incomplete",
                }
            )
    return summaries


@router.get("/projects/{project_id}/manifest", response_model=ProjectManifest)
async def get_project_manifest(project_id: str) -> ProjectManifest:
    """Return the Milestone 1 JSON scene manifest for a project."""
    manifest_path = settings.projects_dir / project_id / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"Manifest not found for project '{project_id}'")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ProjectManifest.model_validate(data)


@router.get("/projects/{project_id}/contact-sheet")
async def get_global_contact_sheet(project_id: str) -> FileResponse:
    """Serve the global sampled-frame contact sheet PNG for a project."""
    cs_path = settings.projects_dir / project_id / "global_contact_sheet.png"
    if not cs_path.exists():
        raise HTTPException(status_code=404, detail="Global contact sheet not found")
    return FileResponse(cs_path, media_type="image/png")


@router.get("/projects/{project_id}/scenes/{scene_id}/contact-sheet")
async def get_scene_contact_sheet(project_id: str, scene_id: str) -> FileResponse:
    """Serve a scene's keyframe contact sheet PNG."""
    cs_path = settings.projects_dir / project_id / "scenes" / scene_id / "contact_sheet.png"
    if not cs_path.exists():
        raise HTTPException(status_code=404, detail="Scene contact sheet not found")
    return FileResponse(cs_path, media_type="image/png")


@router.post("/projects/{project_id}/phase2a")
async def start_phase2a(request: Request, project_id: str) -> dict[str, str]:
    """Trigger Phase 2A (Character Identity & Re-ID) for an analyzed project."""
    project_dir = settings.projects_dir / project_id
    if not (project_dir / "detections" / "frame_detections.json").exists():
        raise HTTPException(
            status_code=404,
            detail=f"Project '{project_id}' has no frame_detections.json. Run Milestone 1 first.",
        )

    job_manager = request.app.state.job_manager

    def _run(job_id: str, progress_cb: Any) -> None:
        run_phase2a_pipeline(
            project_id=project_id,
            project_dir=project_dir,
            job_id=job_id,
            progress_cb=progress_cb,
        )

    job = job_manager.submit(project_id, _run)
    return {"project_id": project_id, "job_id": job.job_id, "status": job.status.value}


@router.get("/projects/{project_id}/characters", response_model=CharacterDatabase)
async def get_character_database(project_id: str) -> CharacterDatabase:
    """Return the Phase 2A character_database.json for a project."""
    db_path = settings.projects_dir / project_id / "characters" / "character_database.json"
    if not db_path.exists():
        raise HTTPException(status_code=404, detail=f"Character database not found for project '{project_id}'")
    return CharacterDatabase.model_validate_json(db_path.read_text(encoding="utf-8"))


@router.get("/projects/{project_id}/character-contact-sheet")
async def get_character_contact_sheet(project_id: str) -> FileResponse:
    """Serve the Phase 2A character tracking contact sheet JPG."""
    cs_path = settings.projects_dir / project_id / "characters" / "character_tracking_contact_sheet.jpg"
    if not cs_path.exists():
        raise HTTPException(status_code=404, detail="Character tracking contact sheet not found")
    return FileResponse(cs_path, media_type="image/jpeg")


@router.get("/projects/{project_id}/character-report")
async def get_character_identity_report(project_id: str) -> FileResponse:
    """Serve the Phase 2A character_identity_report.html."""
    report_path = settings.projects_dir / project_id / "characters" / "character_identity_report.html"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Character identity report not found")
    return FileResponse(report_path, media_type="text/html")


@router.post("/projects/{project_id}/phase2b")
async def start_phase2b(
    request: Request,
    project_id: str,
    supplied_zip_path: str | None = None,
) -> dict[str, str]:
    """Trigger Phase 2B (Character Appearance Analysis) for a Phase 2A project."""
    project_dir = settings.projects_dir / project_id
    if not (project_dir / "characters" / "character_database.json").exists():
        raise HTTPException(
            status_code=404,
            detail=f"Project '{project_id}' has no character_database.json. Run Phase 2A first.",
        )

    zip_p = Path(supplied_zip_path) if supplied_zip_path else None
    job_manager = request.app.state.job_manager

    def _run(job_id: str, progress_cb: Any) -> None:
        run_phase2b_pipeline(
            project_id=project_id,
            project_dir=project_dir,
            supplied_zip_path=zip_p,
            job_id=job_id,
            progress_cb=progress_cb,
        )

    job = job_manager.submit(project_id, _run)
    return {"project_id": project_id, "job_id": job.job_id, "status": job.status.value}


@router.get("/projects/{project_id}/appearance", response_model=CharacterAppearanceReport)
async def get_appearance_report_json(project_id: str) -> CharacterAppearanceReport:
    """Return the Phase 2B character_appearance_report.json for a project."""
    rp = settings.projects_dir / project_id / "characters" / "appearance_analysis" / "character_appearance_report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Character appearance report not found")
    return CharacterAppearanceReport.model_validate_json(rp.read_text(encoding="utf-8"))


@router.get("/projects/{project_id}/appearance-report")
async def get_appearance_report_html(project_id: str) -> FileResponse:
    """Serve the Phase 2B character_appearance_report.html."""
    hp = settings.projects_dir / project_id / "characters" / "appearance_analysis" / "character_appearance_report.html"
    if not hp.exists():
        raise HTTPException(status_code=404, detail="Character appearance HTML report not found")
    return FileResponse(hp, media_type="text/html")


@router.post("/projects/{project_id}/phase2c")
async def start_phase2c(request: Request, project_id: str) -> dict[str, str]:
    """Trigger Phase 2C (Roblox R15 Character Generation) for a Phase 2B project."""
    project_dir = settings.projects_dir / project_id
    if not (project_dir / "characters" / "appearance_analysis" / "character_appearance_profiles.json").exists():
        raise HTTPException(
            status_code=404,
            detail=f"Project '{project_id}' has no Phase 2B appearance profiles. Run Phase 2B first.",
        )

    job_manager = request.app.state.job_manager

    def _run(job_id: str, progress_cb: Any) -> None:
        run_phase2c_pipeline(
            project_id=project_id,
            project_dir=project_dir,
            job_id=job_id,
            progress_cb=progress_cb,
        )

    job = job_manager.submit(project_id, _run)
    return {"project_id": project_id, "job_id": job.job_id, "status": job.status.value}


@router.get("/projects/{project_id}/generated", response_model=CharacterGenerationReport)
async def get_generated_characters_report(project_id: str) -> CharacterGenerationReport:
    """Return the Phase 2C character_generation_report.json for a project."""
    rp = settings.projects_dir / project_id / "characters" / "generated" / "character_generation_report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Character generation report not found")
    return CharacterGenerationReport.model_validate_json(rp.read_text(encoding="utf-8"))


@router.post("/projects/{project_id}/milestone3")
async def start_milestone3(request: Request, project_id: str) -> dict[str, str]:
    """Trigger Milestone 3 (Environment Reconstruction) for a project."""
    project_dir = settings.projects_dir / project_id
    if not (project_dir / "detections" / "frame_detections.json").exists():
        raise HTTPException(status_code=404, detail="frame_detections.json not found. Run Milestone 1 first.")

    job_manager = request.app.state.job_manager

    def _run(job_id: str, progress_cb: Any) -> None:
        run_milestone3_pipeline(
            project_id=project_id,
            project_dir=project_dir,
            job_id=job_id,
            progress_cb=progress_cb,
        )

    job = job_manager.submit(project_id, _run)
    return {"project_id": project_id, "job_id": job.job_id, "status": job.status.value}


@router.get("/projects/{project_id}/environment", response_model=EnvironmentReconstructionReport)
async def get_environment_report(project_id: str) -> EnvironmentReconstructionReport:
    """Return the Milestone 3 environment_reconstruction_report.json."""
    rp = settings.projects_dir / project_id / "environment" / "environment_reconstruction_report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Environment reconstruction report not found")
    return EnvironmentReconstructionReport.model_validate_json(rp.read_text(encoding="utf-8"))
