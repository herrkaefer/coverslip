#!/usr/bin/env python3
"""Download ONNX model artifacts listed in models_manifest.json with SHA256 verification.

Pure standard library (urllib + hashlib) so it runs during Docker build before project
dependencies are installed. Existing local files with a matching SHA256 are skipped.

Usage:
    python scripts/download_models.py --manifest models_manifest.json --output-dir artifacts/exported
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_RELEASE_URL_RE = re.compile(
    r"^https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/([^/]+)$"
)


def resolve_download_url(url: str, token: str | None) -> str:
    """Optionally resolve a GitHub Release URL to its API asset endpoint when a token is set.

    Public GitHub Release assets download directly without authentication. When `GITHUB_TOKEN`
    is provided (for higher API rate limits or private mirrors), resolve the asset through the
    Releases API (`repos/{owner}/{repo}/releases/tags/{tag}`).
    """
    if not token:
        return url
    match = _RELEASE_URL_RE.match(url)
    if not match:
        return url
    owner, repo, tag, filename = match.groups()
    api_url = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
    request = urllib.request.Request(
        api_url,
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "coverslip-downloader",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            release = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # Fall back to the public URL for public repositories.
        print(f"[warn] Could not query GitHub API for {filename}: {exc}")
        return url
    for asset in release.get("assets", []):
        if asset.get("name") == filename:
            return str(asset["url"])
    return url


def download_with_retry(url: str, destination: Path, token: str | None = None) -> None:
    """Download a public Release asset URL to destination (optional token for rate limits/mirrors)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    resolved_url = resolve_download_url(url, token)
    request = urllib.request.Request(resolved_url, headers={"User-Agent": "coverslip-downloader"})
    if token and "github.com" in url:
        request.add_header("Authorization", f"token {token}")
        if "api.github.com" in resolved_url:
            request.add_header("Accept", "application/octet-stream")
    with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(destination)


def ensure_asset(
    entry: dict,
    output_dir: Path,
    token: str | None,
    *,
    allow_missing: bool = False,
) -> None:
    filename = entry["filename"]
    destination = output_dir / filename
    expected = entry.get("sha256", "").lower()

    if destination.is_file() and expected:
        actual = sha256_file(destination)
        if actual == expected:
            print(f"[skip] {filename} already present and SHA256 verified")
            return
        print(f"[warn] {filename} SHA256 mismatch, re-downloading")

    url = entry.get("url")
    if not url:
        message = f"No URL configured for {filename}"
        if allow_missing:
            print(f"[skip] {message}")
            return
        raise SystemExit(message)

    print(f"[download] {filename} <- {url}")
    download_with_retry(url, destination, token=token)

    if expected:
        actual = sha256_file(destination)
        if actual != expected:
            destination.unlink(missing_ok=True)
            raise SystemExit(
                f"SHA256 mismatch for {filename}: expected {expected}, got {actual}"
            )
        print(f"[ok] {filename} SHA256 verified")
    else:
        print(f"[warn] {filename} has no pinned SHA256 in manifest")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Coverslip model artifacts.")
    parser.add_argument("--manifest", default="models_manifest.json")
    parser.add_argument("--output-dir", default="artifacts/exported")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Optional: public releases need no token; set GITHUB_TOKEN for higher limits or private mirrors.
    token = os.environ.get("GITHUB_TOKEN")

    for entry in manifest.get("assets", []):
        ensure_asset(entry, output_dir, token, allow_missing=args.allow_missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
