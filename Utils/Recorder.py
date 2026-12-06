# !/usr/bin/env python
"""
@Project      : POLARIS
@File         : Recorder.py
@Author       : Yunchar
@Description  : Local JSONL metrics, optional SwanLab logging, and raw-return model selection.
@Reference    : None.
"""

import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit


class Recorder:
    """
    Persist scalar metrics locally and optionally mirror them to SwanLab.
    Methods:
        1. __init__: Initialization.
        2. log: Append scalar metrics at one environment step.
        3. close: Finish the optional SwanLab run.
    """

    def __init__(
        self,
        result_dir: str,
        use_swanlab: bool,
        project: str,
        workspace: str,
        run_name: str,
        config: dict[str, object],
    ) -> None:
        """
        Initialization.
        Args:
            result_dir: Experiment output directory.
            use_swanlab: Whether to enable SwanLab when installed.
            project: SwanLab project name.
            workspace: SwanLab workspace name.
            run_name: Experiment run name.
            config: Serializable experiment configuration.
        """
        # Setups
        self.result_dir = Path(result_dir).resolve()
        self.result_dir.mkdir(parents=True, exist_ok=True)

        # Parameters
        self.metrics_path = self.result_dir / "metrics.jsonl"
        self.status_path = self.result_dir / "swanlab_status.json"
        self.last_status_time = -float('inf')
        self.last_sync_error = None

        # Components
        self.swanlab = None
        self.run = None
        if use_swanlab:
            try:
                import swanlab

                logging = config.get('log_cfg', {})
                settings = swanlab.Settings(
                    interactive=False,
                    on_online_error='offline',
                    probe={'monitor': False},
                    terminal={'proxy_type': 'stdout'},
                    core={'record_batch': logging.get('swanlab_record_batch', 512),
                          'record_interval': logging.get('swanlab_record_interval_seconds', 5.0)},
                )
                self.run = swanlab.init(
                    project=project,
                    workspace=workspace,
                    experiment_name=run_name,
                    config=config,
                    mode=os.environ.get('SWANLAB_MODE', logging.get('swanlab_mode', 'online')),
                    settings=settings,
                )
                self.swanlab = swanlab
                self._write_swanlab_status()
            except (ImportError, RuntimeError) as error:
                print(f"SwanLab disabled: {error}")

    def log(self, metrics: dict[str, float], env_step: int) -> None:
        """
        Append scalar metrics at one environment step.
        Args:
            metrics: Scalar metric mapping.
            env_step: Global environment step.
        """
        if not metrics:
            return
        record = {"env_step": int(env_step)}
        record.update({key: float(value) for key, value in metrics.items()})
        with self.metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.swanlab is not None:
            try:
                self.swanlab.log(metrics, step=env_step)
                self.last_sync_error = None
            except (OSError, RuntimeError) as error:
                self.last_sync_error = type(error).__name__
                print(f'SwanLab logging error ({self.last_sync_error}); metrics retained at {self.metrics_path}.')
            self._write_swanlab_status()

    def _write_swanlab_status(self, force: bool = False) -> None:
        """Expose SDK retry diagnostics locally without tokens or signed object URLs."""
        now = time.monotonic()
        if self.run is None or (not force and now - self.last_status_time < 30.0):
            return
        self.last_status_time = now
        status = {'mode': self.run.mode, 'run_id': self.run.id, 'pending_records': None, 'failures': []}
        status['last_sync_error'] = self.last_sync_error
        # SwanLab 0.10.x has no public upload-health API. Treat optional internal
        # diagnostics as best effort so future SDK changes cannot break training.
        transport = getattr(getattr(self.run, '_core', None), '_transport', None)
        if transport is not None:
            try:
                status['pending_records'] = len(transport.pending_records())
                for failure in transport.last_failures():
                    error = failure.exception
                    request = getattr(error, 'request', None)
                    status['failures'].append({
                        'exception': type(error).__name__, 'http_status': failure.status,
                        'host': urlsplit(getattr(request, 'url', '') or '').hostname,
                        'record_types': sorted({record.WhichOneof('record_type') or 'unknown'
                                                for record in failure.records}),
                    })
            except (AttributeError, TypeError, ValueError):
                status['diagnostics_unavailable'] = True
        self.status_path.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')

    def close(self) -> None:
        """
        Finish the optional SwanLab run.
        """
        if self.swanlab is not None:
            try:
                self.swanlab.finish()
            except (OSError, RuntimeError) as error:
                self.last_sync_error = type(error).__name__
                print(f'SwanLab finish error ({self.last_sync_error}); local logs are retained for later sync.')
            self._write_swanlab_status(force=True)
