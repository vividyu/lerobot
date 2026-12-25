"""Offline tests of Studio pick datasets with real LeRobot v3 readers and H.264 files."""

import json
from pathlib import Path

import numpy as np
import pytest
from filelock import FileLock

from studio.backend.pick_dataset import PickFrame, inspect_dataset, save_episode

pytestmark = pytest.mark.dataset

REPO = "local/jade_pick_v1"
TASK = "夹起白色玉石，放在灯箱外的垫子上"


def _frames(n: int = 3, offset: int = 0) -> list[PickFrame]:
    result = []
    for i in range(n):
        t = 24 + i / 10
        state = [v + offset + i for v in (960, 1800, 1250, 2100, 2048, 2460)]
        result.append(
            PickFrame(
                front=np.full((480, 640, 3), (120 + 20 * i, offset, 8), np.uint8),
                wrist=np.full((480, 640, 3), (8, offset, 100 + 20 * i), np.uint8),
                state=state,
                action=[v + 3 * j for j, v in enumerate(state)],
                front_time=t,
                wrist_time=t + 0.012,
                state_time=t + 0.02,
                action_time=t + 0.021,
            )
        )
    return result


def _snapshot(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_append_and_reopen_every_frame_with_lerobot(tmp_path: Path) -> None:
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / REPO
    assert inspect_dataset(REPO, TASK, 10, base_dir=tmp_path)["episodes"] == 0
    assert not root.exists()
    episodes = [_frames(3), _frames(5, 50), _frames(2, 100)]
    total = 0
    for index, frames in enumerate(episodes):
        total += len(frames)
        status = save_episode(REPO, f" {TASK} ", 10, frames, base_dir=tmp_path)
        assert status == {"root": str(root), "episodes": index + 1, "total_frames": total}
        assert inspect_dataset(REPO, TASK, 10, base_dir=tmp_path) == status

    ds = LeRobotDataset(REPO, root=root, video_backend="pyav")
    assert (ds.num_episodes, ds.num_frames, ds.fps) == (3, 10, 10)
    assert ds.meta.robot_type == "nexarm_follower"
    assert ds.features["action"]["names"] == [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    assert ds.features["observation.state"]["names"] == ds.features["action"]["names"]
    assert ds.features["observation.images.front"]["info"]["video.codec"] == "h264"
    assert ds.features["observation.images.wrist"]["info"]["video.codec"] == "h264"
    assert "front_time" not in ds.features
    row = 0
    for episode, frames in enumerate(episodes):
        timing = root / "timing" / f"episode-{episode:06d}.jsonl"
        events = [json.loads(s) for s in timing.read_text(encoding="utf-8").splitlines()]
        assert len(events) == len(frames)
        for i, frame in enumerate(frames):
            sample = ds[row]
            assert sample["episode_index"].item() == episode
            assert sample["frame_index"].item() == i
            assert sample["timestamp"].item() == pytest.approx(i / 10)
            assert sample["task"] == TASK
            assert sample["observation.state"].tolist() == frame.state
            assert sample["action"].tolist() == frame.action
            assert events[i] == {
                "frame_index": i,
                "front_time": frame.front_time,
                "wrist_time": frame.wrist_time,
                "state_time": frame.state_time,
                "action_time": frame.action_time,
            }
            for name in ("front", "wrist"):
                image = sample[f"observation.images.{name}"]
                assert image.shape == (3, 480, 640)
                np.testing.assert_allclose(image[:, 0, 0].numpy() * 255, getattr(frame, name)[0, 0], atol=5)
            row += 1
    actions = np.asarray([f.action for episode in episodes for f in episode])
    np.testing.assert_allclose(ds.meta.stats["action"]["mean"], actions.mean(0))
    np.testing.assert_allclose(ds.meta.stats["action"]["std"], actions.std(0), rtol=1e-5)
    for name in ("front", "wrist"):
        rgb = np.asarray([getattr(f, name)[0, 0] for episode in episodes for f in episode])
        stats = ds.meta.stats[f"observation.images.{name}"]
        np.testing.assert_allclose(stats["mean"].flatten(), rgb.mean(0) / 255, atol=1e-5)


@pytest.mark.parametrize(
    "repo_id", ["foreign/arm", "local/../x", "local/a/b", "local/CON", "local/.hidden"]
)
def test_refuse_nonlocal_paths(tmp_path: Path, repo_id: str) -> None:
    with pytest.raises(ValueError):
        inspect_dataset(repo_id, TASK, 10, base_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_reject_foreign_or_incompatible_datasets(tmp_path: Path) -> None:
    other = tmp_path / "local" / "other" / "meta"
    other.mkdir(parents=True)
    (other / "info.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="已有其他数据"):
        save_episode("local/other", TASK, 10, _frames(), base_dir=tmp_path)
    assert (other / "info.json").read_text(encoding="utf-8") == "{}"
    save_episode(REPO, TASK, 10, _frames(), base_dir=tmp_path)
    with pytest.raises(ValueError, match="任务"):
        save_episode(REPO, "another task", 10, _frames(), base_dir=tmp_path)
    with pytest.raises(ValueError, match="帧率"):
        inspect_dataset(REPO, TASK, 20, base_dir=tmp_path)
    path = tmp_path / REPO / "meta/info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["features"]["action"]["names"].reverse()
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="action"):
        inspect_dataset(REPO, TASK, 10, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("index", "key", "invalid"),
    [
        (0, "front", np.zeros((480, 640, 3), np.float32)),
        (0, "wrist", np.zeros((640, 480, 3), np.uint8)),
        (0, "state", [900] * 5),
        (0, "action", [4096] * 6),
        (1, "front_time", 24.0),
        (0, "wrist_time", float("nan")),
        (0, "action_time", 24.0),
    ],
)
def test_invalid_capture_never_commits(tmp_path: Path, index: int, key: str, invalid: object) -> None:
    frames = _frames(2)
    setattr(frames[index], key, invalid)
    with pytest.raises(ValueError):
        save_episode(REPO, TASK, 10, frames, base_dir=tmp_path)
    assert not (tmp_path / REPO).exists()


def test_missing_old_video_and_inconsistent_statistics_block_append(tmp_path: Path) -> None:
    root = tmp_path / REPO
    for _ in range(2):
        save_episode(REPO, TASK, 10, _frames(), base_dir=tmp_path)
    first = root / "videos/observation.images.wrist/chunk-000/file-000.mp4"
    first.rename(first.with_suffix(".bak"))
    before = _snapshot(root)
    with pytest.raises(ValueError, match="缺少文件"):
        save_episode(REPO, TASK, 10, _frames(), base_dir=tmp_path)
    assert _snapshot(root) == before
    stats = root / "meta/stats.json"
    payload = json.loads(stats.read_text(encoding="utf-8"))
    payload["action"]["count"] = [100]
    stats.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="统计量"):
        inspect_dataset(REPO, TASK, 10, base_dir=tmp_path)


def test_failed_publication_restores_previous_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / REPO
    save_episode(REPO, TASK, 10, _frames(), base_dir=tmp_path)
    original = _snapshot(root)
    replace = Path.replace

    def fail_final_step(path: Path, target: Path) -> Path:
        if target == root / "meta/info.json":
            raise PermissionError("injected publish error")
        return replace(path, target)

    with monkeypatch.context() as mock:
        mock.setattr(Path, "replace", fail_final_step)
        with pytest.raises(PermissionError, match="injected"):
            save_episode(REPO, TASK, 10, _frames(2, 50), base_dir=tmp_path)
    assert _snapshot(root) == original
    assert save_episode(REPO, TASK, 10, _frames(2, 50), base_dir=tmp_path)["total_frames"] == 5


def test_reject_concurrent_writers(tmp_path: Path) -> None:
    root = tmp_path / REPO
    root.parent.mkdir()
    with FileLock(root.parent / f".{root.name}.lock"), pytest.raises(RuntimeError, match="正在保存"):
        save_episode(REPO, TASK, 10, _frames(), base_dir=tmp_path)
    assert not root.exists()


def _patterned_bgr(role: str, idx: int, shape: tuple[int, int, int] = (480, 640, 3)) -> np.ndarray:
    """Create a 4-corner colour-coded, orientation-verifiable, role-distinct BGR frame."""
    h, w, _ = shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Distinct background tint per camera so front/wrist swaps are immediately caught.
    img[:, :] = (30, 40, 210) if role == "front" else (210, 40, 30)
    # Four distinct corner blocks (BGR) to detect cropping, rotation, or mirroring.
    bh, bw = h // 6, w // 6
    img[:bh, :bw] = (0, 0, 255)  # top-left: pure red (in BGR)
    img[:bh, -bw:] = (0, 255, 0)  # top-right: pure green
    img[-bh:, :bw] = (255, 0, 0)  # bottom-left: pure blue
    img[-bh:, -bw:] = (0, 255, 255)  # bottom-right: yellow
    # Moving bright white block encoding frame index.
    mx = int((w * 0.25) + ((idx * 37) % int(w * 0.45)))
    my = int((h * 0.35) + ((idx * 19) % int(h * 0.25)))
    img[my : my + 32, mx : mx + 32] = (240, 240, 240)
    return img


def test_o4_lowres_320x240_legacy_640x480_conflict_and_no_source_mutation(tmp_path: Path) -> None:
    """O4: 320x240 new dataset, legacy 640x480 preservation & hash immutability, non-mutating resize."""
    import hashlib
    from lerobot.datasets import LeRobotDataset
    from studio.backend.pick_dataset import RECORD_SHAPE, dataset_shape, suggest_repo_id
    from studio.backend.pick_recording import resize_bgr_for_record

    # 1. Verify resize_bgr_for_record preserves aspect ratio, corners, and NEVER mutates shared source.
    src_front = _patterned_bgr("front", 3, (480, 640, 3))
    src_wrist = _patterned_bgr("wrist", 3, (480, 640, 3))
    src_front_hash = hashlib.sha256(src_front.tobytes()).hexdigest()
    src_wrist_hash = hashlib.sha256(src_wrist.tobytes()).hexdigest()

    low_front_bgr = resize_bgr_for_record(src_front, RECORD_SHAPE)
    low_wrist_bgr = resize_bgr_for_record(src_wrist, RECORD_SHAPE)
    assert low_front_bgr.shape == (240, 320, 3)
    assert low_wrist_bgr.shape == (240, 320, 3)
    assert hashlib.sha256(src_front.tobytes()).hexdigest() == src_front_hash
    assert hashlib.sha256(src_wrist.tobytes()).hexdigest() == src_wrist_hash
    # Mutating resized output must not touch source buffer.
    low_front_copy = low_front_bgr.copy()
    low_front_copy[:] = 0
    assert hashlib.sha256(src_front.tobytes()).hexdigest() == src_front_hash

    # 2. Build and append a 320x240 dataset; read back first/mid/last frames via LeRobot PyAV.
    repo_320 = "local/jade_pick_table_320x240_v1"
    eps = []
    for ep_i in range(2):
        ep_frames = []
        for i in range(4):
            t = 100.0 + ep_i * 5.0 + i * 0.1
            fbgr = resize_bgr_for_record(_patterned_bgr("front", ep_i * 10 + i), RECORD_SHAPE)
            wbgr = resize_bgr_for_record(_patterned_bgr("wrist", ep_i * 10 + i), RECORD_SHAPE)
            state = [960 + ep_i * 10 + i, 1800, 1250 + i * 2, 2100, 2048, 2400 - i * 5]
            action = [v + 2 for v in state]
            ep_frames.append(
                PickFrame(
                    front=fbgr[:, :, ::-1].copy(),
                    wrist=wbgr[:, :, ::-1].copy(),
                    state=state,
                    action=action,
                    front_time=t,
                    wrist_time=t + 0.008,
                    state_time=t + 0.015,
                    action_time=t + 0.017,
                )
            )
        eps.append(ep_frames)
        status = save_episode(repo_320, TASK, 10, ep_frames, base_dir=tmp_path, shape=RECORD_SHAPE)
        assert status["episodes"] == ep_i + 1

    root_320 = tmp_path / repo_320
    assert dataset_shape(repo_320, base_dir=tmp_path) == (240, 320, 3)
    ds = LeRobotDataset(repo_320, root=root_320, video_backend="pyav")
    assert (ds.num_episodes, ds.num_frames, ds.fps) == (2, 8, 10)
    for idx in (0, len(ds) // 2, len(ds) - 1):
        sample = ds[idx]
        front = sample["observation.images.front"]
        wrist = sample["observation.images.wrist"]
        assert tuple(front.shape) == (3, 240, 320)
        assert tuple(wrist.shape) == (3, 240, 320)
        # Front has reddish background (R > B), wrist has bluish background (B > R) -> not swapped!
        f_mid = front[:, 120, 160].numpy() * 255
        w_mid = wrist[:, 120, 160].numpy() * 255
        assert f_mid[0] > f_mid[2] + 80
        assert w_mid[2] > w_mid[0] + 80
        # Verify 4 corners survive H.264 compression without cropping or flipping:
        # top-left = red, top-right = green, bottom-left = blue, bottom-right = yellow (R+G).
        tl = front[:, 10, 10].numpy() * 255
        tr = front[:, 10, 310].numpy() * 255
        bl = front[:, 230, 10].numpy() * 255
        br = front[:, 230, 310].numpy() * 255
        assert tl[0] > 180 and tl[1] < 60 and tl[2] < 60
        assert tr[1] > 180 and tr[0] < 60 and tr[2] < 60
        assert bl[2] > 180 and bl[0] < 60 and bl[1] < 60
        assert br[0] > 180 and br[1] > 180 and br[2] < 60
        assert sample["task"] == TASK

    # 3. Legacy 640x480 dataset keeps exact byte hash on incompatible 320x240 write attempt,
    #    can still append 640x480 cleanly, and suggests a distinct new repo_id.
    legacy_repo = "local/jade_pick_legacy_v1"
    save_episode(legacy_repo, TASK, 10, _frames(3), base_dir=tmp_path, shape=(480, 640, 3))
    legacy_root = tmp_path / legacy_repo
    assert dataset_shape(legacy_repo, base_dir=tmp_path) == (480, 640, 3)
    legacy_before = _snapshot(legacy_root)

    suggested = suggest_repo_id(legacy_repo, RECORD_SHAPE, base_dir=tmp_path)
    assert suggested == "local/jade_pick_legacy_320x240_v1"
    with pytest.raises(ValueError, match="分辨率"):
        save_episode(legacy_repo, TASK, 10, eps[0], base_dir=tmp_path, shape=RECORD_SHAPE)
    # Byte-for-byte hash immutability of legacy dataset!
    assert _snapshot(legacy_root) == legacy_before
    # Appending matching 640x480 episode still works cleanly.
    appended = save_episode(legacy_repo, TASK, 10, _frames(2, 40), base_dir=tmp_path, shape=(480, 640, 3))
    assert appended["episodes"] == 2 and appended["total_frames"] == 5

