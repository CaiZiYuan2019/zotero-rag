from __future__ import annotations

from pathlib import Path
from typing import Any

from ..backup import create_backup, plan_restore_backup, resolve_backup_manifest
from ..diagnostics import run_runtime_diagnostics
from ..documents import get_document as get_document_record
from ..documents import list_documents as list_document_records
from ..embeddings import StubEmbeddingProvider, index_normalized_document, search_vector_index
from ..embeddings.indexer import require_embedding_profile, select_profile
from ..extractors import build_extract_recovery_plan
from ..index import verify_vector_index
from ..models import describe_embedding_profile, list_embedding_model_catalog
from ..pipeline import (
    build_progress_report,
    cancel_ingest_job,
    create_reembed_plan,
    pause_ingest_job,
    resume_ingest_job,
    start_ingest_job,
    start_reembed_job,
)
from ..providers import build_qwen_embedding_provider, provider_readiness
from ..review import explain_attachment_review
from ..zotero.reading import search_records, with_hints
from ..runtime import config_as_public_dict, initialize_runtime, resync_metadata, scan_zotero_shadow
from ..search import (
    fulltext_search,
    get_collection_tree,
    list_collections,
    metadata_search,
    normalize_query_image,
    search_by_collection,
)
from .security import AccessDenied, verify_api_access

try:
    from fastapi import HTTPException
except ImportError:  # pragma: no cover - optional API extra
    HTTPException = Exception  # type: ignore[misc, assignment]


# Server-side limits for pagination and image-return parameters.
MAX_LIST_LIMIT = 1000
MAX_TOP_K = 100
MAX_MAX_IMAGES = 20
MAX_MAX_IMAGE_BYTES = 5 * 1024 * 1024


def _clamp_int(value: Any, default: int, max_value: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    if n < 1:
        n = default
    return min(n, max_value)


def _client_error(status_code: int = 400) -> HTTPException:
    """Return a generic HTTP error to avoid leaking internal details."""
    return HTTPException(status_code=status_code, detail="invalid request")


def _as_str_list(value: Any) -> list[str] | None:
    """Coerce a JSON scalar/list into a list of strings (or None)."""
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None]
    return [str(value)]


def _job_flag(payload: dict[str, Any], name: str, default: bool = False) -> bool:
    """Only an explicit JSON boolean can enable a potentially billable operation."""
    value = payload.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a JSON boolean")
    return value


def _find_project_root(start: Path) -> Path:
    path = start.resolve()
    if path.is_file():
        path = path.parent
    for parent in [path, *path.parents]:
        if (parent / "pyproject.toml").is_file() or (parent / ".git").is_dir():
            return parent
    return path.parent if path.name == "config" else path


_ENV_BASENAME_ALLOWLIST = frozenset({".env"})


def _resolve_env_path(env_value: str, allowed_root: Path) -> Path:
    if not env_value:
        raise ValueError("env path is required")
    parsed = Path(env_value)
    if ".." in parsed.parts:
        raise ValueError(f"env path must not contain '..': {env_value}")
    if parsed.is_absolute():
        resolved = parsed.resolve()
    else:
        resolved = (allowed_root / parsed).resolve()
    try:
        resolved.relative_to(allowed_root.resolve())
    except ValueError as exc:
        raise ValueError(f"env path must be inside project root: {env_value}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"env file not found: {env_value}")
    basename = resolved.name
    if basename not in _ENV_BASENAME_ALLOWLIST and not basename.startswith(".env."):
        raise ValueError(f"env filename must be '.env' or '.env.*': {env_value}")
    return resolved


def _resolve_backup_out_dir(out_dir: str | Path, allowed_root: Path) -> Path:
    parsed = Path(str(out_dir))
    if ".." in parsed.parts:
        raise ValueError(f"backup output path must not contain '..': {out_dir}")
    resolved = (allowed_root / parsed).resolve()
    try:
        resolved.relative_to(allowed_root.resolve())
    except ValueError as exc:
        raise ValueError(f"backup output path must be inside {allowed_root}: {out_dir}") from exc
    return resolved


def create_app(config_path: str | Path = "config/config.toml") -> Any:
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException, Request
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("FastAPI is not installed. Install zotero-rag[api].") from exc

    # With postponed annotations enabled, FastAPI resolves the dependency
    # signature through module globals. Request is imported lazily to keep the
    # API extra optional, so expose it here before route functions are defined.
    globals()["Request"] = Request

    config, ledger = initialize_runtime(config_path)
    project_root = _find_project_root(Path(config_path))
    # Disable interactive docs and OpenAPI schema when API token enforcement is
    # enabled so the specification does not leak endpoint details publicly.
    docs_disabled = config.server.require_api_token
    app = FastAPI(
        title="ZoteroRAG",
        version="0.1.0",
        docs_url=None if docs_disabled else "/docs",
        redoc_url=None if docs_disabled else "/redoc",
        openapi_url=None if docs_disabled else "/openapi.json",
    )

    def _resolve_profile(profile_name: str | None, mode: str | None = None) -> dict[str, Any]:
        try:
            if mode is not None:
                return select_profile(ledger, profile_name=profile_name, mode=mode)
            if profile_name:
                return require_embedding_profile(ledger, profile_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        raise HTTPException(status_code=400, detail="profile_name is required")

    def require_access(
        request: Request,
        x_api_token: str | None = Header(default=None, alias="X-API-Token"),
    ) -> None:
        try:
            verify_api_access(
                supplied_token=x_api_token,
                client_host=request.client.host if request.client else None,
                require_api_token=config.server.require_api_token,
            )
        except AccessDenied as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/health", dependencies=[Depends(require_access)])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status", dependencies=[Depends(require_access)])
    def status() -> dict[str, Any]:
        return {
            "runtime": config_as_public_dict(config),
            "state": ledger.status_summary(),
            "progress": build_progress_report(ledger),
        }

    @app.get("/diagnostics", dependencies=[Depends(require_access)])
    def diagnostics(verify_vectors: bool = False, self_test_vector_store: bool = False) -> dict[str, Any]:
        return run_runtime_diagnostics(
            config,
            ledger,
            verify_vectors=verify_vectors,
            self_test_vector_store=self_test_vector_store,
        )

    @app.get("/providers/status", dependencies=[Depends(require_access)])
    def providers_status() -> dict[str, Any]:
        return provider_readiness(".env")

    @app.get("/progress", dependencies=[Depends(require_access)])
    def progress(include_ingest_plan: bool = True, recent_limit: int = 10) -> dict[str, Any]:
        return build_progress_report(
            ledger,
            include_ingest_plan=include_ingest_plan,
            recent_limit=recent_limit,
        )

    @app.get("/models/embedding", dependencies=[Depends(require_access)])
    def list_embedding_models() -> dict[str, Any]:
        return list_embedding_model_catalog(ledger)

    @app.post("/models/embedding/activate", dependencies=[Depends(require_access)])
    def activate_embedding_model(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            activated = ledger.activate_embedding_profile(
                profile_name=str(payload["profile_name"]),
                mode=str(payload["mode"]),
            )
        except KeyError:
            raise _client_error(400) from None
        except ValueError:
            raise _client_error(400) from None
        return {"model": describe_embedding_profile(activated), **list_embedding_model_catalog(ledger)}

    @app.get("/vectors", dependencies=[Depends(require_access)])
    def list_vector_indexes() -> dict[str, Any]:
        return {"indexes": ledger.list_vector_indexes()}

    @app.get("/vectors/{profile_name}/verify", dependencies=[Depends(require_access)])
    def verify_vectors(profile_name: str) -> dict[str, Any]:
        _resolve_profile(profile_name, mode=None)
        return verify_vector_index(ledger, profile_name).to_dict()

    @app.get("/jobs", dependencies=[Depends(require_access)])
    def list_jobs(kind: str | None = None, status: str | None = None, limit: int | None = 50) -> dict[str, Any]:
        return {"jobs": ledger.list_jobs(kind=kind, status=status, limit=_clamp_int(limit, 50, MAX_LIST_LIMIT))}

    @app.get("/jobs/{job_id}", dependencies=[Depends(require_access)])
    def get_job(job_id: str) -> dict[str, Any]:
        job = ledger.get_job(job_id, include_events=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job not found: {job_id}")
        return {"job": job}

    @app.post("/scan", dependencies=[Depends(require_access)])
    def scan_shadow(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        return scan_zotero_shadow(
            config,
            ledger,
            refresh_shadow=bool(payload.get("refresh_shadow", True)),
            limit=payload.get("limit"),
            shadow_timeout_seconds=float(payload.get("shadow_timeout_seconds", 30.0)),
        )

    @app.post("/resync-metadata", dependencies=[Depends(require_access)])
    def resync_metadata_endpoint(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        return resync_metadata(
            config,
            ledger,
            refresh_shadow=bool(payload.get("refresh_shadow", True)),
            rebuild_fts=bool(payload.get("rebuild_fts", False)),
            limit=payload.get("limit"),
            shadow_timeout_seconds=float(payload.get("shadow_timeout_seconds", 30.0)),
        )

    @app.post("/ingest/start", dependencies=[Depends(require_access)])
    def ingest_start(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        try:
            execute = _job_flag(payload, "execute")
            for name in ("checked_parent", "zotero_key"):
                if name in payload and (not isinstance(payload[name], str) or not payload[name].strip()):
                    raise ValueError(f"{name} must be a non-empty key when supplied")
            kwargs: dict[str, Any] = dict(
                mode=str(payload.get("mode", "incremental")),  # type: ignore[arg-type]
                zotero_key=payload.get("zotero_key"),
                checked_parent=payload.get("checked_parent"),
                paths=config.paths,
                include_multimodal=_job_flag(payload, "include_multimodal", True),
                execute=execute,
            )
            if execute:
                env_path = _resolve_env_path(str(payload.get("env", ".env")), project_root)
                kwargs["embedding_env_path"] = env_path
                kwargs["extract_manager"] = _build_extract_manager(
                    ledger,
                    config.paths.extract_cache_dir,
                    env_path,
                    extract_config=config.extract,
                )
                kwargs["extract_cache_dir"] = config.paths.extract_cache_dir
                kwargs["normalized_dir"] = config.paths.normalized_dir
                kwargs["vector_store_dir"] = config.paths.vector_store_dir
                kwargs["extract_config"] = config.extract
                kwargs["batch_publish"] = config.ingest.batch_publish
            return start_ingest_job(ledger, **kwargs)
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except RuntimeError:
            # M10: a busy runner lock / active job is a client-visible
            # conflict, not a server failure.
            raise _client_error(400) from None
        except (FileNotFoundError, ValueError):
            raise _client_error(400) from None

    @app.post("/ingest/pause", dependencies=[Depends(require_access)])
    def ingest_pause(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return pause_ingest_job(
                ledger,
                str(payload["job_id"]),
                reason=str(payload.get("reason", "manual pause")),
            )
        except KeyError:
            raise _client_error(400) from None
        except ValueError as exc:
            detail = "job not found" if "not found" in str(exc).lower() else "invalid request"
            raise HTTPException(status_code=404 if detail == "job not found" else 400, detail=detail) from exc

    @app.post("/ingest/resume", dependencies=[Depends(require_access)])
    def ingest_resume(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            if _job_flag(payload, "execute"):
                raise ValueError("HTTP resume only refreshes the plan. Use ingest resume --execute in the CLI.")
            return resume_ingest_job(
                ledger,
                str(payload["job_id"]),
                reason=str(payload.get("reason", "manual resume")),
                paths=config.paths,
            )
        except KeyError:
            raise _client_error(400) from None
        except ValueError as exc:
            detail = "job not found" if "not found" in str(exc).lower() else "invalid request"
            raise HTTPException(status_code=404 if detail == "job not found" else 400, detail=detail) from exc

    @app.post("/ingest/cancel", dependencies=[Depends(require_access)])
    def ingest_cancel(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return cancel_ingest_job(
                ledger,
                str(payload["job_id"]),
                reason=str(payload.get("reason", "manual cancel")),
            )
        except KeyError:
            raise _client_error(400) from None
        except ValueError as exc:
            detail = "job not found" if "not found" in str(exc).lower() else "invalid request"
            raise HTTPException(status_code=404 if detail == "job not found" else 400, detail=detail) from exc

    @app.post("/review/include", dependencies=[Depends(require_access)])
    def include_attachment(payload: dict[str, Any]) -> dict[str, str]:
        try:
            key = str(payload["attachment_key"])
        except KeyError:
            raise _client_error(400) from None
        reason = str(payload.get("reason", "manual include"))
        ledger.upsert_review_rule(key, "include", reason)
        return {"attachment_key": key, "decision": "include"}

    @app.post("/review/exclude", dependencies=[Depends(require_access)])
    def exclude_attachment(payload: dict[str, Any]) -> dict[str, str]:
        try:
            key = str(payload["attachment_key"])
        except KeyError:
            raise _client_error(400) from None
        reason = str(payload.get("reason", "manual exclude"))
        ledger.upsert_review_rule(key, "exclude", reason)
        return {"attachment_key": key, "decision": "exclude"}

    @app.get("/review", dependencies=[Depends(require_access)])
    def review_rules() -> dict[str, Any]:
        return {
            "rules": ledger.list_review_rules(),
            "candidates": ledger.list_attachments(classification="needs_review"),
        }

    @app.get("/review/explain/{attachment_key}", dependencies=[Depends(require_access)])
    def review_explain(attachment_key: str) -> dict[str, Any]:
        try:
            return explain_attachment_review(ledger, attachment_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/attachments", dependencies=[Depends(require_access)])
    def attachments(classification: str | None = None, limit: int | None = 100) -> dict[str, Any]:
        return {"attachments": ledger.list_attachments(classification=classification, limit=_clamp_int(limit, 100, MAX_LIST_LIMIT))}

    @app.get("/documents", dependencies=[Depends(require_access)])
    def documents(limit: int | None = 50, include_metadata_only: bool = True) -> dict[str, Any]:
        return with_hints(ledger, {
            "documents": list_document_records(
                ledger,
                limit=_clamp_int(limit, 50, MAX_LIST_LIMIT),
                include_metadata_only=include_metadata_only,
            )
        })

    @app.get("/documents/{document_id}", dependencies=[Depends(require_access)])
    def document(
        document_id: str,
        chunk_id: str | None = None,
        include_chunks: bool = False,
        chunk_type: str | None = None,
        limit: int | None = 20,
        consumer: str = "llm_text",
    ) -> dict[str, Any]:
        try:
            record = get_document_record(
                ledger,
                document_id,
                chunk_id=chunk_id,
                include_chunks=include_chunks or bool(chunk_id),
                chunk_type=chunk_type,
                limit=_clamp_int(limit, 20, MAX_LIST_LIMIT),
                consumer=consumer,  # type: ignore[arg-type]
            )
        except ValueError:
            raise _client_error(400) from None
        if record is None:
            raise HTTPException(status_code=404, detail="document not found")
        return with_hints(ledger, {"document": record})

    @app.post("/search/reading-records", dependencies=[Depends(require_access)])
    def search_reading_records(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return search_records(ledger, **payload)
        except (TypeError, ValueError):
            raise _client_error(400) from None

    @app.post("/search/metadata", dependencies=[Depends(require_access)])
    def search_metadata(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return with_hints(ledger, {
                "results": metadata_search(
                    ledger,
                    query=str(payload.get("query", "")),
                    classification=payload.get("classification"),
                    limit=_clamp_int(payload.get("limit", payload.get("top_k", 10)), 10, MAX_TOP_K),
                    consumer=str(payload.get("consumer", "llm_text")),
                    rerank=bool(payload.get("rerank", False)),
                    date_from=payload.get("date_from"),
                    date_to=payload.get("date_to"),
                    authors=_as_str_list(payload.get("authors")),
                    collections=_as_str_list(payload.get("collections")),
                    tags=_as_str_list(payload.get("tags")),
                    item_type=payload.get("item_type"),
                    publication_title=payload.get("publication_title"),
                    doi=payload.get("doi"),
                    sort_by=str(payload.get("sort_by", "score")),
                    sort_order=str(payload.get("sort_order", "desc")),
                    match_mode=str(payload.get("match_mode", "all")),
                )
            })
        except (KeyError, ValueError):
            raise _client_error(400) from None
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @app.get("/search/collections", dependencies=[Depends(require_access)])
    def search_collections_get(tree: bool = False) -> dict[str, Any]:
        if tree:
            return {"collections": get_collection_tree(ledger)}
        return {"collections": list_collections(ledger)}

    @app.post("/search/collections", dependencies=[Depends(require_access)])
    def search_collections_post(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        if bool(payload.get("tree", False)):
            return {"collections": get_collection_tree(ledger)}
        return {"collections": list_collections(ledger)}

    @app.post("/search/by-collection", dependencies=[Depends(require_access)])
    def search_by_collection_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return with_hints(ledger, {
                "results": search_by_collection(
                    ledger,
                    str(payload["collection_key"]),
                    query=payload.get("query"),
                    include_children=bool(payload.get("include_children", False)),
                    limit=_clamp_int(payload.get("limit", payload.get("top_k", 10)), 10, MAX_TOP_K),
                    consumer=str(payload.get("consumer", "llm_text")),
                    sort_by=str(payload.get("sort_by", "score")),
                    sort_order=str(payload.get("sort_order", "desc")),
                )
            })
        except (KeyError, ValueError):
            raise _client_error(400) from None
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @app.post("/search/fulltext", dependencies=[Depends(require_access)])
    def search_fulltext(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return with_hints(ledger, {
                "results": fulltext_search(
                    ledger,
                    document_id=payload.get("document_id"),
                    distinct_documents=payload.get("distinct_documents") is True,
                    include_duplicate_sources=payload.get("include_duplicate_sources") is True,
                    query=str(payload["query"]),
                    chunk_type=payload.get("chunk_type"),
                    limit=_clamp_int(payload.get("limit", payload.get("top_k", 10)), 10, MAX_TOP_K),
                    consumer=str(payload.get("consumer", "llm_text")),
                    image_return=str(payload.get("image_return", "none")),
                    rerank=bool(payload.get("rerank", False)),
                    sort_by=str(payload.get("sort_by", "score")),
                    match_mode=str(payload.get("match_mode", "all")),
                )
            })
        except (KeyError, ValueError):
            raise _client_error(400) from None
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @app.post("/search/text", dependencies=[Depends(require_access)])
    def search_text(payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("query_image") is not None:
            raise HTTPException(status_code=400, detail="text search does not accept query_image")
        try:
            profile = _resolve_profile(payload.get("profile_name"), mode="text")
            provider = explicit_embedding_provider(payload, profile, project_root)
            return with_hints(ledger, {
                "results": search_vector_index(
                    document_id=payload.get("document_id"),
                    distinct_documents=payload.get("distinct_documents") is True,
                    include_duplicate_sources=payload.get("include_duplicate_sources") is True,
                    ledger=ledger,
                    vector_store_dir=config.paths.vector_store_dir,
                    profile_name=profile["name"],
                    query=str(payload["query"]),
                    mode="text",
                    top_k=_clamp_int(payload.get("top_k", 10), 10, MAX_TOP_K),
                    consumer=str(payload.get("consumer", "llm_text")),
                    image_return="none",
                    rerank=bool(payload.get("rerank", False)),
                    provider=provider,
                    vector_backend=profile["backend"],
                )
            })
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError, RuntimeError, ValueError):
            raise _client_error(400) from None

    @app.post("/search/multimodal", dependencies=[Depends(require_access)])
    def search_multimodal(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            query_image = normalize_query_image(
                payload.get("query_image"),
                allowed_roots=[config.paths.data_dir],
            )
        except (FileNotFoundError, ValueError):
            raise _client_error(400) from None
        try:
            profile = _resolve_profile(payload.get("profile_name"), mode="multimodal")
            provider = explicit_embedding_provider(payload, profile, project_root)
            return with_hints(ledger, {
                "results": search_vector_index(
                    document_id=payload.get("document_id"),
                    distinct_documents=payload.get("distinct_documents") is True,
                    include_duplicate_sources=payload.get("include_duplicate_sources") is True,
                    ledger=ledger,
                    vector_store_dir=config.paths.vector_store_dir,
                    profile_name=profile["name"],
                    query=str(payload.get("query_text", payload.get("query", ""))),
                    mode="multimodal",
                    top_k=_clamp_int(payload.get("top_k", 10), 10, MAX_TOP_K),
                    consumer=str(payload.get("consumer", "manual")),
                    image_return=str(payload.get("image_return", "file_ref")),
                    max_images=_clamp_int(payload.get("max_images", 5), 5, MAX_MAX_IMAGES),
                    max_image_bytes=_clamp_int(payload.get("max_image_bytes", 256 * 1024), 256 * 1024, MAX_MAX_IMAGE_BYTES),
                    rerank=bool(payload.get("rerank", False)),
                    query_image_path=query_image.file_path if query_image else None,
                    query_image_base64=query_image.base64_data if query_image else None,
                    query_image_mime_type=query_image.mime_type if query_image else None,
                    provider=provider,
                    vector_backend=profile["backend"],
                )
            })
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError, RuntimeError, ValueError):
            raise _client_error(400) from None

    @app.post("/backup/create", dependencies=[Depends(require_access)])
    def backup_create(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            out_dir = payload["out"]
        except KeyError:
            raise _client_error(400) from None
        allowed_root = config.paths.data_dir / "backups"
        try:
            resolved_out = _resolve_backup_out_dir(out_dir, allowed_root)
        except ValueError:
            raise _client_error(400) from None
        return create_backup(
            config,
            ledger,
            mode=str(payload.get("mode", "snapshot")),
            out_dir=resolved_out,
            config_path=config_path,
        ).to_dict()

    @app.get("/backup/list", dependencies=[Depends(require_access)])
    def backup_list() -> dict[str, Any]:
        return {"backups": ledger.list_backups()}

    @app.post("/backup/restore-plan", dependencies=[Depends(require_access)])
    def backup_restore_plan(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            backup_root = config.paths.data_dir / "backups"
            manifest_path = resolve_backup_manifest(ledger, str(payload["backup"]), backup_root=backup_root)
            return plan_restore_backup(config, manifest_path, backup_root=backup_root).to_dict()
        except KeyError:
            raise _client_error(400) from None
        except (FileNotFoundError, ValueError):
            raise _client_error(400) from None

    @app.get("/extract/jobs", dependencies=[Depends(require_access)])
    def extract_jobs(state: str | None = None, limit: int | None = 50) -> dict[str, Any]:
        return {"jobs": ledger.list_extract_jobs(state=state, limit=_clamp_int(limit, 50, MAX_LIST_LIMIT))}

    @app.get("/extract/recovery-plan", dependencies=[Depends(require_access)])
    def extract_recovery_plan(state: str | None = None, limit: int | None = 50) -> dict[str, Any]:
        return build_extract_recovery_plan(ledger.list_extract_jobs(state=state, limit=limit))

    @app.get("/normalize/artifacts", dependencies=[Depends(require_access)])
    def normalized_artifacts(limit: int | None = 50) -> dict[str, Any]:
        return {"artifacts": ledger.list_normalized_artifacts(limit=_clamp_int(limit, 50, MAX_LIST_LIMIT))}

    @app.get("/normalize/chunks/{document_id}", dependencies=[Depends(require_access)])
    def normalized_chunks(
        document_id: str,
        chunk_type: str | None = None,
        limit: int | None = 20,
    ) -> dict[str, Any]:
        return {"chunks": ledger.list_chunks(document_id, chunk_type=chunk_type, limit=_clamp_int(limit, 20, MAX_LIST_LIMIT))}

    @app.get("/embed/batches", dependencies=[Depends(require_access)])
    def embed_batches(
        profile_name: str | None = None,
        document_id: str | None = None,
        status: str | None = None,
        limit: int | None = 50,
    ) -> dict[str, Any]:
        return {
            "batches": ledger.list_embedding_batches(
                profile_name=profile_name,
                document_id=document_id,
                status=status,
                limit=_clamp_int(limit, 50, MAX_LIST_LIMIT),
            )
        }

    @app.post("/embed/index-normalized", dependencies=[Depends(require_access)])
    def embed_index_normalized(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            profile = _resolve_profile(str(payload["profile_name"]), mode=None)
            provider = explicit_embedding_provider(payload, profile, project_root)
            return index_normalized_document(
                ledger=ledger,
                vector_store_dir=config.paths.vector_store_dir,
                profile_name=profile["name"],
                document_id=str(payload["document_id"]),
                provider=provider,
                allow_stub_provider=payload.get("allow_stub_provider") is True,
                vector_backend=profile["backend"],
            ).to_dict()
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError, RuntimeError, ValueError):
            raise _client_error(400) from None

    @app.post("/reembed/plan", dependencies=[Depends(require_access)])
    def reembed_plan(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            # This endpoint is intentionally read-only. It lets operators audit
            # long rebuild recovery state without creating a job or calling qwen.
            profile = _resolve_profile(str(payload["profile_name"]), mode=None)
            return create_reembed_plan(
                ledger,
                vector_store_dir=config.paths.vector_store_dir,
                profile_name=profile["name"],
                document_id=payload.get("document_id"),
                force=_job_flag(payload, "force"),
            )
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError, RuntimeError, ValueError):
            raise _client_error(400) from None

    @app.post("/reembed/from-normalized", dependencies=[Depends(require_access)])
    def reembed_from_normalized(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            profile = _resolve_profile(str(payload["profile_name"]), mode=None)
            execute = _job_flag(payload, "execute")
            allow_stub = _job_flag(payload, "allow_stub_provider")
            execution_options = {}
            if execute and not allow_stub and profile["provider"] != "stub":
                execution_options["embedding_env_path"] = _resolve_env_path(str(payload.get("env", ".env")), project_root)
            return start_reembed_job(
                ledger,
                vector_store_dir=config.paths.vector_store_dir,
                profile_name=profile["name"],
                document_id=payload.get("document_id"),
                force=_job_flag(payload, "force"),
                execute=execute,
                allow_stub_provider=allow_stub,
                **execution_options,
            )
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError, RuntimeError, ValueError):
            raise _client_error(400) from None

    return app


def _build_extract_manager(
    ledger: Any,
    extract_cache_dir: Any,
    env_path: Path,
    *,
    extract_config: Any = None,
) -> Any:
    from ..config.settings import ExtractConfig
    from ..providers import build_extraction_manager

    return build_extraction_manager(
        ledger, extract_cache_dir, env_path, extract_config or ExtractConfig()
    )


def explicit_embedding_provider(payload: dict[str, Any], profile: dict[str, Any], project_root: Path) -> Any:
    provider_name = payload.get("embedding_provider")
    if provider_name is None:
        provider_name = "stub" if payload.get("allow_stub_provider") is True else profile["provider"]
    if provider_name == "stub":
        return StubEmbeddingProvider(dimension=int(profile["dimension"]))
    if provider_name in ("qwen3vl", "dashscope"):
        resolved_env_path = _resolve_env_path(str(payload.get("env", ".env")), project_root)
        return build_qwen_embedding_provider(profile, resolved_env_path)
    raise ValueError(f"unsupported embedding_provider: {provider_name}")
