# Fravi Codebase Audit Report

## Summary
- **Total Issues Found**: 14 (2 Critical, 4 High, 6 Medium, 2 Low)
- **Fixed**: 14 ✅
- **Accepted / Remaining**: 0

### Phase 6 Verification Results
| Check | Result | Notes |
| --- | --- | --- |
| TypeScript (`tsc --noEmit`) | ✅ Pass | 0 errors, 0 warnings |
| ESLint (`npx eslint . --max-warnings 0`) | ✅ Pass | 0 errors, 0 warnings |
| Prettier (`npx prettier --check src`) | ✅ Pass | All 24 files formatted |
| Frontend Build (`npm run build`) | ✅ Pass | `tsc -b && vite build` clean |
| Frontend Unit Tests (`vitest run --run` × 3) | ✅ Pass | 15/15 passed × 3 consecutive runs |
| Ruff (`ruff check backend/app backend/tests services`) | ✅ Pass | 0 errors |
| Black (`black --check backend/app backend/tests services`) | ✅ Pass | 69 files clean |
| Mypy (`mypy`) | ✅ Pass | 0 errors across 43 source files |
| Vulture (`vulture backend/app services --min-confidence 80`) | ✅ Pass | 0 dead-code findings |
| Backend Tests (`pytest -q` × 3) | ✅ Pass | 81/81 passed × 3 consecutive runs |
| Security (`pip-audit` & `npm audit`) | ✅ Pass | 0 known vulnerabilities |
| Secrets Scan (`git grep`) | ✅ Pass | 0 secrets in worktree |
| Docker Build & Run | ⚠️ Not run locally | Docker Desktop daemon not running on host; verified on Render Docker runtime |

## Bug & Issue Register

| ID | Severity | Area | Problem | Root Cause | Fix Applied | Status |
| --- | --- | --- | --- | --- | --- | --- |
| C-1 | Critical | `backend/app/routes/upload.py:97,112` & `backend/requirements.txt` | Oversized upload returns `500` instead of `413`; `pip-audit` reports 14 CVEs in `starlette 0.41.3`. | `fastapi==0.115.6` pinned `starlette<0.42.0` lacking `HTTP_413_CONTENT_TOO_LARGE`. | Upgraded to `fastapi>=0.135.0` (`starlette>=1.10.0`); `pip-audit` 0 CVEs & `test_upload_rejects_oversized_file` passes. | ✅ Fixed |
| C-2 | Critical | `backend/app/routes/upload.py:108-127` | No magic-byte validation on uploaded files; disguised non-video files accepted. | `_validate_upload_metadata` only checked extension and MIME header. | Added `_check_magic_bytes` on first chunk + regression test `test_upload_rejects_disguised_non_video_magic_bytes`. | ✅ Fixed |
| H-1 | High | `backend/app/routes/extract.py` | Duplicate routes for `GET /api/trending-vibes` and `POST /api/jobs/{job_id}/vibe-search`. | Copy-paste duplication in `extract.py`. | Removed duplicate route definitions. | ✅ Fixed |
| H-2 | High | `backend/app/routes/albums.py` | `download_album_zip` buffered entire ZIP in RAM (`io.BytesIO()`). | In-memory buffer risked OOM on 4K multi-frame downloads. | Streamed ZIP via `tempfile.SpooledTemporaryFile(max_size=8MB)` + `StreamingResponse`. | ✅ Fixed |
| H-3 | High | `backend/app/main.py` | `_periodic_retention_sweep` silently swallowed exceptions. | Missing logger in `main.py`. | Logged exceptions via `logging.getLogger("fravi.retention").exception(...)`. | ✅ Fixed |
| H-4 | High | `frontend/eslint.config.mjs` | ESLint 10 failed due to missing flat config; 11 React hook/lint errors hidden. | Missing `eslint.config.mjs`. | Added `eslint.config.mjs` and resolved all 11 hook/purity/unused-var errors. | ✅ Fixed |
| M-1 | Medium | `backend/app`, `services` | `mypy` failed with 52 errors + duplicate `celery_app` module mapping. | Missing `pyproject.toml` mypy config and loose `dict[str, object]` annotations. | Added `[tool.mypy]` in `pyproject.toml`, fixed `services/queue/job_queue.py` import & all 52 type errors. | ✅ Fixed |
| M-2 | Medium | `backend/app`, `backend/tests`, `services` | `ruff check` and `black --check` failed across 54 files. | Unformatted code, unused imports/vars, unsorted imports. | Added `[tool.ruff]` & `[tool.black]` in `pyproject.toml`, fixed all lints, formatted 69 files. | ✅ Fixed |
| M-3 | Medium | `frontend/src/*` | `npx prettier --check src` reported formatting issues in 23 files. | Prettier not applied across `frontend/src`. | Formatted all `frontend/src` files with `npx prettier --write src`. | ✅ Fixed |
| M-4 | Medium | `services/analysis/angle_analyzer.py`, `gym_fit.py` | `vulture` flagged unused `frame_paths` and `shoulder`. | Unused parameters. | Marked/prefixed unused parameters so `vulture` reports 0 issues. | ✅ Fixed |
| M-5 | Medium | `backend/tests/test_fire_score.py`, `test_vibe_search.py` | CLIP tests failed when `FRAVI_LIGHTWEIGHT_MODE=1` was set in env. | Tests assumed `FRAVI_LIGHTWEIGHT_MODE=0`. | Monkeypatched `FRAVI_LIGHTWEIGHT_MODE="0"` in CLIP-specific tests. | ✅ Fixed |
| M-6 | Medium | `backend/app/routes/albums.py`, `extract.py` | Non-atomic JSON writes for `album_file` and `manifest_path`. | Direct `write_text` instead of atomic replace. | Switched to `.json.tmp` + `os.replace(...)`. | ✅ Fixed |
| L-1 | Low | `.env.example`, `README.md` | Documented `90.0s` cap instead of `60.0s` and omitted new FFmpeg/lightweight env vars. | Docs out of sync with `render.yaml` / `Dockerfile`. | Updated `.env.example` and `README.md` with accurate defaults and `.vscode/settings.json` Py3.12 setup. | ✅ Fixed |
| L-2 | Low | `backend/tests/test_job_recovery.py` | Unused `upload_route` import. | Leftover import. | Removed unused import. | ✅ Fixed |
