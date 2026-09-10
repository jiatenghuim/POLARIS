# !/usr/bin/env python
"""
@Project      : POLARIS
@File         : Recorder.py
@Author       : Yunchar
@Description  : Local JSONL metrics, optional SwanLab logging, and raw-return model selection.
@Reference    : None.
"""

import json
from pathlib import Path
from typing import Dict, Optional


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

        # Components
        self.swanlab = None
        if use_swanlab:
            try:
                import swanlab

                swanlab.merge_settings({"probe": {"monitor": False}})
                swanlab.init(
                    project=project,
                    workspace=workspace,
                    experiment_name=run_name,
                    config=config,
                )
                self.swanlab = swanlab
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
            self.swanlab.log(metrics, step=env_step)

    def close(self) -> None:
        """
        Finish the optional SwanLab run.
        """
        if self.swanlab is not None:
            self.swanlab.finish()
