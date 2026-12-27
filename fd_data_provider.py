"""Deterministic dataset provisioning and SHA-256 integrity verification.

Streamlit-free module that keeps Factory Doctor cleanly decoupled from any
specific hosting provider. Security & integrity guarantees:
  1. Local pre-existing files always take precedence (zero network calls).
  2. Production downloads are HTTPS-only and restricted to trusted hosts
     (Hugging Face / GitHub Release, or the exact host of an explicitly
     configured `FD_DATA_BASE_URL`).
  3. Redirects to non-HTTPS schemes or untrusted hosts are rejected.
  4. Downloads stream to a sibling `.part` file and are atomically promoted
     only after exact byte-size and SHA-256 verification. `.part` files and
     symlinks are never loaded or deserialized.
  5. Feature pickle caches (`F_train.pkl`, `F_test.pkl`) must pass exact
     manifest SHA-256 verification before `pd.read_pickle` is ever called.
  6. Supports nested remote paths (e.g. Hugging Face Dataset repositories such
     as `kavinhibrizy/factory-doctor-data`).

No credentials or personal access tokens are hardcoded. No synthetic data is
ever substituted for missing competition files.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST_NAME = "data_manifest.json"
CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer
DOWNLOAD_TIMEOUT_S = 90

DEFAULT_TRUSTED_HOSTS: tuple[str, ...] = (
    # Hugging Face Hub & official LFS / CDN / XetHub redirect endpoints (exact FQDNs only)
    "huggingface.co",
    "hub.huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
    "cas-bridge.xethub.hf.co",
    "cas-server.xethub.hf.co",
    "cas-server.xethub-eu.hf.co",
    "transfer.xethub.hf.co",
    "transfer.xethub-eu.hf.co",
    # GitHub Releases
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
)

RAW_REQUIRED_KEYS: tuple[str, ...] = (
    "train_machines",
    "test_machines",
    "train_vibration",
    "test_vibration",
)


def _is_trusted_host(hostname: str | None, trusted_hosts: tuple[str, ...]) -> bool:
    if not hostname:
        return False
    host = hostname.lower().rstrip(".")
    return any(host == th.lower().rstrip(".") for th in trusted_hosts)


def _validate_url(
    url: str,
    *,
    trusted_hosts: tuple[str, ...] = DEFAULT_TRUSTED_HOSTS,
    allow_local_file_scheme: bool = False,
) -> tuple[bool, str | None]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "file":
        if allow_local_file_scheme:
            return True, None
        return False, "Refusing non-HTTPS URL scheme 'file' in production download."
    if parsed.scheme != "https":
        return False, f"Refusing non-HTTPS URL scheme '{parsed.scheme}'. Only HTTPS downloads are allowed."
    if not _is_trusted_host(parsed.hostname, trusted_hosts):
        return False, f"Refusing untrusted download host '{parsed.hostname}'."
    return True, None


class _StrictHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensure HTTP redirects stay on HTTPS and remain within trusted hosts."""

    def __init__(self, trusted_hosts: tuple[str, ...]) -> None:
        super().__init__()
        self._trusted_hosts = trusted_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        ok, err = _validate_url(newurl, trusted_hosts=self._trusted_hosts, allow_local_file_scheme=False)
        if not ok:
            raise urllib.error.URLError(err or f"Blocked redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest for a local file using streaming reads."""
    if path.name.endswith(".part"):
        raise ValueError(f"Refusing to read temporary .part file: {path.name}")
    if path.is_symlink():
        raise ValueError(f"Refusing to read symlinked asset: {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    """Load and validate the dataset manifest JSON."""
    path = manifest_path or (DEFAULT_BASE_DIR / DEFAULT_MANIFEST_NAME)
    if not path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("assets"), dict):
        raise ValueError("Invalid dataset manifest schema: expected top-level 'assets' mapping.")
    return data


def verify_local_asset(
    path: Path,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> tuple[bool, str | None]:
    """Check whether a local file exists, is safe (non-symlink, non-.part), and matches size/SHA-256."""
    if path.name.endswith(".part"):
        return False, f"Refusing temporary .part file: {path.name}"
    if path.is_symlink():
        return False, f"Refusing symlinked file: {path.name}"
    if not path.exists() or not path.is_file():
        return False, f"File missing: {path.name}"
    actual_size = int(path.stat().st_size)
    if expected_size is not None and actual_size != int(expected_size):
        return False, f"Size mismatch for {path.name}: got {actual_size} bytes, expected {expected_size} bytes."
    if expected_sha256:
        actual_hash = sha256_file(path)
        if actual_hash.lower() != expected_sha256.lower():
            return False, f"SHA-256 mismatch for {path.name}: got {actual_hash[:12]}..., expected {expected_sha256[:12]}..."
    return True, None


def verify_manifest_asset_before_load(
    asset_key: str,
    target_path: Path,
    manifest_path: Path | None = None,
) -> tuple[bool, str | None]:
    """Verify exact manifest byte size and SHA-256 immediately before deserializing a pickle/npz."""
    try:
        manifest = load_manifest(manifest_path)
    except Exception as exc:
        return False, f"Cannot verify {target_path.name}: {type(exc).__name__}"
    entry = manifest.get("assets", {}).get(asset_key)
    if not isinstance(entry, dict):
        return False, f"Asset key '{asset_key}' not registered in data_manifest.json."
    expected_sha = str(entry.get("sha256") or "")
    if not expected_sha:
        return False, f"No SHA-256 registered for '{asset_key}' in data_manifest.json."
    expected_size = int(entry["size_bytes"]) if entry.get("size_bytes") is not None else None
    return verify_local_asset(target_path, expected_sha256=expected_sha, expected_size=expected_size)


def resolve_asset_url(
    entry: dict[str, Any],
    base_url: str | None = None,
    *,
    trusted_hosts: tuple[str, ...] = DEFAULT_TRUSTED_HOSTS,
    allow_local_file_scheme: bool = False,
) -> str | None:
    """Resolve a validated HTTPS download URL supporting nested remote paths.

    For Hugging Face Datasets, set `FD_DATA_BASE_URL` to:
      `https://huggingface.co/datasets/<user>/<repo>/resolve/main`
    Nested `remote_path` values (e.g. `data/train_vibration.npy`) are preserved.
    """
    explicit = str(entry.get("url") or "").strip()
    if explicit:
        ok, _ = _validate_url(
            explicit,
            trusted_hosts=trusted_hosts,
            allow_local_file_scheme=allow_local_file_scheme,
        )
        return explicit if ok else None

    effective_base = (base_url or "").strip().rstrip("/")
    if not effective_base:
        return None
    parsed_base = urllib.parse.urlparse(effective_base)
    host_list = list(trusted_hosts)
    if parsed_base.hostname and not _is_trusted_host(parsed_base.hostname, tuple(host_list)):
        # Only honor explicitly configured host if user passed base_url intentionally via env/secret
        return None
    ok, _ = _validate_url(
        effective_base,
        trusted_hosts=tuple(host_list),
        allow_local_file_scheme=allow_local_file_scheme,
    )
    if not ok:
        return None

    remote_path = str(
        entry.get("remote_path")
        or entry.get("relative_path")
        or entry.get("remote_name")
        or ""
    ).strip().replace("\\", "/").lstrip("/")
    if not remote_path or ".." in remote_path.split("/"):
        return None
    return f"{effective_base}/{urllib.parse.quote(remote_path, safe='/')}"


def download_and_verify_asset(
    url: str,
    target_path: Path,
    *,
    expected_sha256: str,
    expected_size: int | None = None,
    timeout: int = DOWNLOAD_TIMEOUT_S,
    trusted_hosts: tuple[str, ...] = DEFAULT_TRUSTED_HOSTS,
    allow_local_file_scheme: bool = False,
) -> tuple[bool, str | None]:
    """Atomically download a trusted HTTPS asset to `target_path` and verify SHA-256."""
    if target_path.name.endswith(".part"):
        return False, "Target path must not end with .part."
    ok_url, err_url = _validate_url(
        url,
        trusted_hosts=trusted_hosts,
        allow_local_file_scheme=allow_local_file_scheme,
    )
    if not ok_url:
        return False, err_url

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    h = hashlib.sha256()
    total = 0

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "FactoryDoctor-DataProvider/1.1"},
        )
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme == "file" and allow_local_file_scheme:
            opener = urllib.request.build_opener()
        else:
            opener = urllib.request.build_opener(_StrictHTTPSRedirectHandler(trusted_hosts))

        with opener.open(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                total += len(chunk)

        if expected_size is not None and total != int(expected_size):
            tmp_path.unlink(missing_ok=True)
            return False, f"Downloaded size mismatch for {target_path.name}: got {total}, expected {expected_size}."

        actual_hash = h.hexdigest()
        if actual_hash.lower() != expected_sha256.lower():
            tmp_path.unlink(missing_ok=True)
            return (
                False,
                f"SHA-256 verification failed for {target_path.name}: "
                f"got {actual_hash[:12]}..., expected {expected_sha256[:12]}...",
            )

        os.replace(tmp_path, target_path)
        return True, None
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        return False, f"HTTP {exc.code} while downloading {target_path.name}."
    except urllib.error.URLError as exc:
        tmp_path.unlink(missing_ok=True)
        return False, f"Network error while downloading {target_path.name}: {exc.reason}"
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return False, f"Download failed for {target_path.name}: {type(exc).__name__}"


def load_healthy_reference_json(path: Path) -> dict[str, Any] | None:
    """Load and validate compact empirical healthy-reference quantiles JSON."""
    if not path.exists() or path.is_symlink() or path.name.endswith(".part"):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "n_healthy" not in data or "quantiles" not in data:
            return None
        qmap = data["quantiles"]
        req_cols = ("log_rms", "crest", "kurt", "e450_kurt", "max_abs_excess_b")
        req_qs = ("p50", "p90", "p95", "p99", "p995")
        for col in req_cols:
            if col not in qmap or not isinstance(qmap[col], dict):
                return None
            for qk in req_qs:
                val = float(qmap[col][qk])
                if not np.isfinite(val):
                    return None
        return {
            "n_healthy": int(data["n_healthy"]),
            "quantiles": {col: {qk: float(qmap[col][qk]) for qk in req_qs} for col in req_cols},
            "provenance": data.get("provenance", {}),
        }
    except Exception:
        return None


def validate_oof_schema(oof_path: Path, expected_n: int = 20000, expected_k: int = 5) -> tuple[bool, str | None]:
    """Validate safety, required keys, shapes, and finiteness of oof_v5_predictions.npz."""
    if not oof_path.exists() or oof_path.is_symlink() or oof_path.name.endswith(".part"):
        return False, "OOF cache file does not exist or is unsafe."
    try:
        with np.load(oof_path, allow_pickle=False) as z:
            required = ("oof_lgb", "oof_xgb", "oof_ens", "y", "fold", "offsets", "classes")
            missing = [k for k in required if k not in z.files]
            if missing:
                return False, f"OOF cache missing required keys: {', '.join(missing)}"
            for key in ("oof_lgb", "oof_xgb", "oof_ens"):
                arr = z[key]
                if arr.shape != (expected_n, expected_k) or not np.isfinite(arr).all():
                    return False, f"OOF array '{key}' has invalid shape {arr.shape} or non-finite values."
            if z["y"].shape != (expected_n,) or z["fold"].shape != (expected_n,):
                return False, "OOF target/fold array length mismatch."
            if z["offsets"].shape != (expected_k,) or z["classes"].shape != (expected_k,):
                return False, "OOF offsets/classes shape mismatch."
        return True, None
    except Exception as exc:
        return False, f"Could not read OOF cache: {type(exc).__name__}"


def provision_datasets(
    base_dir: Path = DEFAULT_BASE_DIR,
    *,
    manifest_path: Path | None = None,
    base_url: str | None = None,
    download_missing: bool = False,
    verify_existing_hash: bool = False,
    include_feature_caches: bool = True,
    trusted_hosts: tuple[str, ...] = DEFAULT_TRUSTED_HOSTS,
) -> dict[str, Any]:
    """Inspect local availability and optionally download verified missing assets."""
    mpath = manifest_path or (base_dir / DEFAULT_MANIFEST_NAME)
    manifest = load_manifest(mpath)
    env_name = str(manifest.get("base_url_env") or "FD_DATA_BASE_URL")
    effective_base = base_url if base_url is not None else os.environ.get(env_name, "")

    assets: dict[str, dict[str, Any]] = manifest["assets"]
    statuses: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    downloaded: list[str] = []
    used_local: list[str] = []

    for key, entry in assets.items():
        if not include_feature_caches and entry.get("group") == "feature_cache":
            statuses[key] = {"status": "skipped", "relative_path": entry["relative_path"]}
            continue

        rel = str(entry["relative_path"])
        target = base_dir / rel
        expected_sha = str(entry.get("sha256") or "")
        expected_size = int(entry["size_bytes"]) if entry.get("size_bytes") is not None else None

        if target.exists():
            if verify_existing_hash:
                ok, err = verify_local_asset(target, expected_sha, expected_size)
                if ok:
                    statuses[key] = {"status": "local_verified", "relative_path": rel}
                    used_local.append(key)
                    continue
                errors.append(err or f"Verification failed for {rel}")
                statuses[key] = {"status": "invalid_local", "relative_path": rel, "error": err}
                continue
            ok, err = verify_local_asset(target, expected_sha256=None, expected_size=expected_size)
            if ok:
                statuses[key] = {"status": "local", "relative_path": rel}
                used_local.append(key)
                continue
            errors.append(err or f"Size check failed for {rel}")
            statuses[key] = {"status": "invalid_local", "relative_path": rel, "error": err}
            continue

        if not download_missing:
            statuses[key] = {"status": "missing", "relative_path": rel}
            continue

        url = resolve_asset_url(entry, effective_base, trusted_hosts=trusted_hosts)
        if not url:
            statuses[key] = {
                "status": "missing_no_url",
                "relative_path": rel,
                "error": f"No valid trusted HTTPS URL configured for {rel} (set {env_name} or manifest url).",
            }
            continue

        ok, err = download_and_verify_asset(
            url,
            target,
            expected_sha256=expected_sha,
            expected_size=expected_size,
            trusted_hosts=trusted_hosts,
        )
        if ok:
            statuses[key] = {"status": "downloaded_verified", "relative_path": rel}
            downloaded.append(key)
        else:
            errors.append(err or f"Failed to download {rel}")
            statuses[key] = {"status": "download_failed", "relative_path": rel, "error": err}

    raw_ready = all(
        statuses.get(k, {}).get("status") in ("local", "local_verified", "downloaded_verified")
        for k in RAW_REQUIRED_KEYS
    )
    oof_ready = statuses.get("oof_cache", {}).get("status") in (
        "local",
        "local_verified",
        "downloaded_verified",
    )
    href_ready = statuses.get("healthy_ref", {}).get("status") in (
        "local",
        "local_verified",
        "downloaded_verified",
    )
    f_train_ready = statuses.get("f_train", {}).get("status") in (
        "local",
        "local_verified",
        "downloaded_verified",
    )

    missing_required = [
        k for k in RAW_REQUIRED_KEYS
        if statuses.get(k, {}).get("status") not in ("local", "local_verified", "downloaded_verified")
    ]

    return {
        "mode": "full" if raw_ready else "cloud_upload",
        "manifest_version": str(manifest.get("version", "unknown")),
        "raw_ready": raw_ready,
        "oof_ready": oof_ready,
        "healthy_ref_ready": href_ready,
        "f_train_ready": f_train_ready,
        "missing_required": missing_required,
        "used_local": used_local,
        "downloaded": downloaded,
        "errors": errors,
        "statuses": statuses,
    }
