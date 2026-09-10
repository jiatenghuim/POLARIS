"""Upload locally saved SwanLab runs to the project in the active YAML config."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import swanlab
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "Cfgs" / "POLARIS_SAC.yaml"
DEFAULT_LOG_DIR = PROJECT_ROOT / "swanlog"
MANIFEST_NAME = ".uploaded_to_swanlab.json"
DEFAULT_ACTIVE_WINDOW_SECONDS = 120


def configure_console_encoding() -> None:
    """Keep SwanLab's Unicode status output usable in Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_destination(config_path: Path) -> tuple[str, str]:
    """Read the SwanLab workspace and project from a POLARIS YAML config."""
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}

    log_config = config.get("log_cfg", {})
    project = log_config.get("project")
    workspace = log_config.get("workspace")
    if not project or not workspace:
        raise ValueError(
            f"{config_path} must define both log_cfg.project and log_cfg.workspace."
        )
    return str(workspace), str(project)


def has_run_data(run_dir: Path) -> bool:
    """Return whether a SwanLab run directory contains nonempty event data."""
    return any(data_file.stat().st_size > 0 for data_file in run_dir.glob("*.swanlab"))


def run_fingerprint(run_dir: Path) -> list[dict[str, Any]]:
    """Build a lightweight identity for a run's event files."""
    return [
        {
            "name": data_file.name,
            "size": data_file.stat().st_size,
            "modified_ns": data_file.stat().st_mtime_ns,
        }
        for data_file in sorted(run_dir.glob("*.swanlab"))
        if data_file.stat().st_size > 0
    ]


def is_recently_written(run_dir: Path, active_window_seconds: int) -> bool:
    """Avoid uploading a run that is likely still being written by training."""
    data_files = [data_file for data_file in run_dir.glob("*.swanlab") if data_file.stat().st_size > 0]
    if not data_files:
        return False
    latest_write = max(data_file.stat().st_mtime for data_file in data_files)
    return time.time() - latest_write < active_window_seconds


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Read prior successful uploads, tolerating a missing manifest."""
    if not manifest_path.exists():
        return {"runs": {}}
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    return manifest if isinstance(manifest, dict) else {"runs": {}}


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Persist each successful upload immediately to make reruns idempotent."""
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, ensure_ascii=False, indent=2)
        manifest_file.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload local SwanLab runs to the workspace and project in a POLARIS config."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--dry-run", action="store_true", help="List runs without uploading them.")
    parser.add_argument("--force", action="store_true", help="Upload runs even if previously recorded as synced.")
    parser.add_argument(
        "--active-window-seconds",
        type=int,
        default=DEFAULT_ACTIVE_WINDOW_SECONDS,
        help="Skip runs written within this many seconds; use 0 to include them.",
    )
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    config_path = args.config.resolve()
    log_dir = args.log_dir.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not log_dir.is_dir():
        raise FileNotFoundError(f"SwanLab log directory not found: {log_dir}")

    workspace, project = load_destination(config_path)
    destination = {"workspace": workspace, "project": project}
    settings = swanlab.Settings(project={"workspace": workspace, "name": project})
    manifest_path = log_dir / MANIFEST_NAME
    manifest = load_manifest(manifest_path)
    manifest.setdefault("runs", {})

    run_directories = [
        run_dir for run_dir in sorted(log_dir.glob("run-*")) if run_dir.is_dir() and has_run_data(run_dir)
    ]
    if not run_directories:
        print("No nonempty SwanLab runs found.")
        return

    print(f"Destination: workspace={workspace}, project={project}")
    pending_count = 0
    uploaded_count = 0
    failed_runs: list[str] = []
    for run_dir in run_directories:
        if args.active_window_seconds > 0 and is_recently_written(run_dir, args.active_window_seconds):
            print(f"Skipping possibly active run: {run_dir.name}")
            continue

        fingerprint = run_fingerprint(run_dir)
        previous = manifest["runs"].get(run_dir.name)
        already_uploaded = previous == {"destination": destination, "fingerprint": fingerprint}
        if already_uploaded and not args.force:
            print(f"Skipping already uploaded run: {run_dir.name}")
            continue

        pending_count += 1
        if args.dry_run:
            print(f"Would upload: {run_dir.name}")
            continue

        print(f"Uploading: {run_dir.name}")
        try:
            swanlab.sync(run_dir, settings=settings)
        except Exception as error:
            failed_runs.append(run_dir.name)
            print(f"Upload failed for {run_dir.name}: {error}", file=sys.stderr)
            continue
        manifest["runs"][run_dir.name] = {
            "destination": destination,
            "fingerprint": fingerprint,
        }
        save_manifest(manifest_path, manifest)
        uploaded_count += 1
        print(f"Uploaded: {run_dir.name}")

    if args.dry_run:
        print(f"Dry run complete: {pending_count} run(s) would be uploaded.")
    elif failed_runs:
        print(
            f"Upload incomplete: {uploaded_count} run(s) uploaded; "
            f"{len(failed_runs)} failed: {', '.join(failed_runs)}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    else:
        print(f"Upload complete: {uploaded_count} run(s) uploaded.")


if __name__ == "__main__":
    main()
