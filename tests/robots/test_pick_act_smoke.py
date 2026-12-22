"""Offline integration from Studio's two-camera pick writer to a real ACT optimizer step."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from safetensors import safe_open

pytestmark = pytest.mark.dataset


@pytest.fixture
def work_dir() -> Iterator[Path]:
    # A checkpoint and its Adam state can be large. Don't retain them between test runs.
    with TemporaryDirectory(prefix="nexarm-act-") as directory:
        yield Path(directory)


def test_pick_dataset_trains_act_offline(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datasets")
    pytest.importorskip("av")
    pytest.importorskip("accelerate")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("HF_HOME", str(work_dir / "hf"))
    monkeypatch.setenv("TORCH_HOME", str(work_dir / "torch"))
    cache = work_dir / "datasets"
    monkeypatch.setenv("HF_LEROBOT_HOME", str(cache))
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("PYTHONPATH", str(root / "src"), prepend=os.pathsep)

    from studio.backend.pick_dataset import PickFrame, save_episode

    repo_id = "local/jade_pick_place_v1"
    frames = []
    for i in range(12):
        t = 100.0 + i / 10
        state = [v + i for v in (960, 1800, 1250, 2100, 2048, 2460)]
        frames.append(
            PickFrame(
                front=np.full((480, 640, 3), (80 + i, 20, 10), dtype=np.uint8),
                wrist=np.full((480, 640, 3), (10, 40, 120 + i), dtype=np.uint8),
                state=state,
                action=[v + 12 for v in state],
                front_time=t,
                wrist_time=t + 0.01,
                state_time=t + 0.02,
                action_time=t + 0.025,
            )
        )
    saved = save_episode(repo_id, "夹起玉石并在固定垫子上松爪", 10, frames, base_dir=cache)

    # Use Studio's explicit local path and 2 s action chunk. Keep the RGB backbone,
    # VAE, temporal padding, and optimizer, shrinking the transformer for CPU tests.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--dataset.repo_id={repo_id}",
            f"--dataset.root={saved['root']}",
            "--dataset.video_backend=pyav",
            "--dataset.image_transforms.enable=false",
            "--policy.type=act",
            "--policy.device=cpu",
            "--policy.use_amp=false",
            "--policy.pretrained_backbone_weights=null",
            "--policy.chunk_size=20",
            "--policy.n_action_steps=1",
            "--policy.dim_model=32",
            "--policy.dim_feedforward=128",
            "--policy.n_encoder_layers=1",
            "--policy.n_vae_encoder_layers=1",
            "--policy.push_to_hub=false",
            "--trackio.enable=false",
            "--batch_size=1",
            "--num_workers=0",
            "--steps=1",
            "--log_freq=1",
            "--save_freq=1",
            "--output_dir=train",
        ],
        cwd=work_dir,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = work_dir / "train" / "checkpoints" / "000001"
    model = checkpoint / "pretrained_model"
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    assert config["pretrained_backbone_weights"] is None
    for camera in ("front", "wrist"):
        assert config["input_features"][f"observation.images.{camera}"]["shape"] == [3, 480, 640]
    assert config["input_features"]["observation.state"]["shape"] == [6]
    assert config["output_features"]["action"]["shape"] == [6]
    assert (model / "model.safetensors").is_file()

    # A finite, nonzero first moment rules out a skipped optimizer step.
    optimizer = checkpoint / "training_state" / "optimizer_state.safetensors"
    with safe_open(optimizer, framework="numpy") as state:
        moments = [state.get_tensor(k) for k in state.keys() if k.endswith("/exp_avg")]
        assert all(np.isfinite(v).all() for v in moments)
        assert any(np.any(v) for v in moments)
