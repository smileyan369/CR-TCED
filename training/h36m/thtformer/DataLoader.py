#把txt数据转换成另一种格式（目前不清楚什么格式）
# DataLoader.py
import os
import glob
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def _compute_stats_from_seqs(seqs: List[np.ndarray]) -> dict:
    """
    Compute global mean/std from training sequences in meters.
    Returns shape (1, N*3) for compatibility with denormalization.
    """
    if not seqs:
        raise ValueError("Cannot compute normalization stats from empty training sequences.")

    total_frames = 0
    sum_vec = None
    sumsq_vec = None

    for seq in seqs:
        x = (seq.astype(np.float64) / 1000.0).reshape(-1, seq.shape[1] * seq.shape[2])
        if sum_vec is None:
            sum_vec = np.zeros((x.shape[1],), dtype=np.float64)
            sumsq_vec = np.zeros((x.shape[1],), dtype=np.float64)
        sum_vec += x.sum(axis=0)
        sumsq_vec += (x * x).sum(axis=0)
        total_frames += x.shape[0]

    mean = (sum_vec / max(total_frames, 1)).astype(np.float32, copy=False)
    var = (sumsq_vec / max(total_frames, 1)) - mean.astype(np.float64) ** 2
    var = np.maximum(var, 1e-12)
    std = np.sqrt(var).astype(np.float32, copy=False)
    std = np.maximum(std, 1e-6)

    return {"mean": mean.reshape(1, -1), "std": std.reshape(1, -1)}


def _stats_are_valid(stats: dict, dim: int) -> bool:
    if not stats or "mean" not in stats or "std" not in stats:
        return False
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if mean.shape != (1, dim) or std.shape != (1, dim):
        return False
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        return False
    if float(std.min()) < 1e-6:
        return False
    if float(std.max()) > 2.0:
        return False
    return True

# ============================================================
#  siMLPe preprocessing utils (ported, behavior-aligned)
#  - expmap2rotmat_torch
#  - rotmat2xyz_torch (FK for Human3.6M 32-joint kinematic tree)
# ============================================================

def _some_variables_h36m():
    """
    Human3.6M forward kinematics tree (32 joints) used by siMLPe.
    Returns:
        parent: (32,)
        offset: (32,3)
    """
    parent = np.array(
        [0, 1, 2, 3, 4, 5, 1, 7, 8, 9, 10, 1, 12, 13, 14, 15, 13,
         17, 18, 19, 20, 21, 20, 23, 13, 25, 26, 27, 28, 29, 28, 31]
    ) - 1

    offset = np.array([
        0.000000, 0.000000, 0.000000, -132.948591, 0.000000, 0.000000,
        0.000000, -442.894612, 0.000000, 0.000000, -454.206447, 0.000000,
        0.000000, 0.000000, 162.767078, 0.000000, 0.000000, 74.999437,
        132.948826, 0.000000, 0.000000, 0.000000, -442.894413, 0.000000,
        0.000000, -454.206590, 0.000000, 0.000000, 0.000000, 162.767426,
        0.000000, 0.000000, 74.999948, 0.000000, 0.100000, 0.000000,
        0.000000, 233.383263, 0.000000, 0.000000, 257.077681, 0.000000,
        0.000000, 121.134938, 0.000000, 0.000000, 115.002227, 0.000000,
        0.000000, 257.077681, 0.000000, 0.000000, 151.034226, 0.000000,
        0.000000, 278.882773, 0.000000, 0.000000, 251.733451, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 99.999627,
        0.000000, 100.000188, 0.000000, 0.000000, 0.000000, 0.000000,
        0.000000, 257.077681, 0.000000, 0.000000, 151.031437, 0.000000,
        0.000000, 278.892924, 0.000000, 0.000000, 251.728680, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 99.999888,
        0.000000, 137.499922, 0.000000, 0.000000, 0.000000, 0.000000
    ], dtype=np.float32).reshape(-1, 3)

    return parent.astype(np.int64), offset.astype(np.float32)


def expmap2rotmat_torch(r: torch.Tensor) -> torch.Tensor:
    """
    Converts expmap to rotation matrices using Rodrigues' formula.
    r: (N,3)
    return: (N,3,3)
    """
    theta = torch.norm(r, 2, 1)  # (N,)
    r0 = r / (theta.unsqueeze(1).repeat(1, 3) + 1e-7)  # (N,3)

    # skew-symmetric matrix
    r1 = torch.zeros_like(r0).repeat(1, 3)  # (N,9)
    r1[:, 1] = -r0[:, 2]
    r1[:, 2] =  r0[:, 1]
    r1[:, 5] = -r0[:, 0]
    r1 = r1.view(-1, 3, 3)
    r1 = r1 - r1.transpose(1, 2)

    n = r1.shape[0]
    I = torch.eye(3, 3, device=r.device, dtype=r.dtype).unsqueeze(0).repeat(n, 1, 1)
    sin = torch.sin(theta).unsqueeze(1).repeat(1, 9).view(-1, 3, 3)
    cos = (1 - torch.cos(theta)).unsqueeze(1).repeat(1, 9).view(-1, 3, 3)
    R = I + sin * r1 + cos * torch.matmul(r1, r1)
    return R


def _fkl_torch(rotmat: torch.Tensor, parent: np.ndarray, offset: np.ndarray) -> torch.Tensor:
    """
    Forward kinematics for Human3.6M 32-joint tree (siMLPe).
    rotmat: (T,32,3,3)
    return: (T,32,3)
    """
    T = rotmat.shape[0]
    j_n = offset.shape[0]
    device = rotmat.device
    dtype = rotmat.dtype

    p3d = torch.from_numpy(offset).to(device=device, dtype=dtype).unsqueeze(0).repeat(T, 1, 1).clone()
    R = rotmat.view(T, j_n, 3, 3).clone()

    for i in range(1, j_n):
        if parent[i] >= 0:
            R[:, i] = torch.matmul(R[:, i], R[:, parent[i]]).clone()
            p3d[:, i] = torch.matmul(p3d[0, i], R[:, parent[i]]) + p3d[:, parent[i]]
    return p3d


def rotmat2xyz_torch(rotmat: torch.Tensor) -> torch.Tensor:
    """
    rotmat: (T,32,3,3)
    return: (T,32,3)
    """
    assert rotmat.ndim == 4 and rotmat.shape[1] == 32
    parent, offset = _some_variables_h36m()
    return _fkl_torch(rotmat, parent, offset)


# ============================================================
#  Robust txt reader (comma separated floats)
#  FINAL behavior:
#    - Always return (T, 99) float32
#    - Accept rows with 99 or 100 (frame_id+99)
#    - If some rows are 97/98 due to missing trailing zeros: pad to 99/100
#    - If a file contains no 99/100 rows: raise error (and caller will skip file)
# ============================================================

def _read_txt_pose_file(path: str) -> np.ndarray:
    """
    Robust reader that ENFORCES siMLPe expected dims.

    Final output: (T, 99) float32.
    Supported raw per-line dims:
      - 99  (33*3 expmap)
      - 100 (frame_id + 99) -> drop first -> 99
      - 97/98 (usually missing trailing zeros) -> pad zeros to 99 (or 100 then drop)
    """
    rows: List[List[float]] = []
    lens: List[int] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            # keep only non-empty fields; empty treated as missing and will be padded
            vals = [float(p) for p in parts if p != ""]
            if len(vals) == 0:
                continue
            rows.append(vals)
            lens.append(len(vals))

    if len(rows) == 0:
        raise ValueError(f"Empty/invalid txt: {path}")

    from collections import Counter
    cnt = Counter(lens)

    # Prefer correct dims if present.
    # If both 99 and 100 exist, choose 99 as target (easier: already correct).
    if 99 in cnt:
        D_target = 99
    elif 100 in cnt:
        D_target = 100
    else:
        raise ValueError(
            f"{path}: cannot find any 99/100-dim rows. histogram={cnt.most_common(8)}"
        )

    fixed: List[List[float]] = []
    for v in rows:
        if len(v) == D_target:
            fixed.append(v)
            continue

        # If target is 99 and row is 100, drop leading frame_id
        if D_target == 99 and len(v) == 100:
            fixed.append(v[1:])
            continue

        # If row is shorter by <=3, pad zeros (common corruption: missing trailing zeros)
        if len(v) < D_target and (D_target - len(v)) <= 3:
            fixed.append(v + [0.0] * (D_target - len(v)))
            continue

        # If target is 100 and row is 99, pad a dummy leading id (then we drop it later anyway)
        if D_target == 100 and len(v) == 99:
            fixed.append([0.0] + v)
            continue

        raise ValueError(
            f"{path}: inconsistent row dim {len(v)} vs target {D_target}. "
            f"histogram={cnt.most_common(8)}"
        )

    arr = np.asarray(fixed, dtype=np.float32)

    # If D_target==100, drop frame_id => 99
    if arr.shape[1] == 100:
        arr = arr[:, 1:]

    if arr.shape[1] != 99:
        raise ValueError(f"{path}: final dim is {arr.shape[1]}, expected 99.")

    return arr


# ============================================================
#  H36M dataset: EXACT siMLPe preprocessing, HCMLP output format
# ============================================================

class H36MSiMLPeTxtDataset(Dataset):
    """
    EXACT siMLPe preprocessing:
      txt (T,99) -> (T,33,3)
      pose_info[:,:2]=0
      remove joint0 => 32 joints expmap
      expmap->rotmat
      FK -> xyz (T,32,3) in millimeters
      select 22 joints (siMLPe used_joint_indexes)
      sample_rate=2
      sliding windows with window_stride
      data_aug: time-reversal with p=0.5 (train only)
      output in meters (/1000) and HCMLP format:
        past:   (3,T_in,22)
        future: (3,T_out,22)
    """

    def __init__(
        self,
        data_root: str,
        subjects: List[str],
        T_in: int,
        T_out: int,
        window_stride: int,
        frame_sampling_rate: int,
        joints_use: List[int],
        augment: bool,
        aug_time_reverse_prob: float,
        normalize: bool = False,
        stats: Optional[dict] = None,
        split_name: str = "train",
        test_protocol: str = "sliding",
        test_per_action: int = 256,
        test_seed: int = 1234,
    ):
        super().__init__()
        self.data_root = self._resolve_data_root(data_root)
        self.subjects = list(subjects)
        self.T_in = int(T_in)
        self.T_out = int(T_out)
        self.window_stride = max(int(window_stride), 1)
        self.sample_rate = max(int(frame_sampling_rate), 1)
        self.joints_use = np.asarray(joints_use, dtype=np.int64)
        self.augment = bool(augment) and (split_name == "train")
        self.aug_p = float(aug_time_reverse_prob)
        self.normalize = bool(normalize)
        self.stats_mean = None
        self.stats_std = None
        if self.normalize:
            if not stats or ("mean" not in stats) or ("std" not in stats):
                raise ValueError("Normalization is enabled but stats(mean/std) are missing.")
            mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, -1)
            std = np.asarray(stats["std"], dtype=np.float32).reshape(1, -1)
            self.stats_mean = mean
            self.stats_std = np.maximum(std, 1e-6)

        # ---- Paper DA: Gaussian noise + front-back flip ----
        # Read augmentation hyper-params from config.py (Config.*).
        # Fallback to 0.0 if the field does not exist, so it is safe in other projects.
        try:
            from .config import Config  # local project config
            self.gauss_prob = float(getattr(Config, "AUG_NOISE_PROB", getattr(Config, "AUG_GAUSS_NOISE_PROB", 0.0)))
            self.gauss_std_mm = float(getattr(Config, "AUG_NOISE_STD", getattr(Config, "AUG_GAUSS_NOISE_STD_MM", 0.0)))
            self.fb_prob = float(getattr(Config, "AUG_FBFLIP_PROB", getattr(Config, "AUG_FRONT_BACK_FLIP_PROB", 0.0)))
            self.fb_axis = int(getattr(Config, "AUG_FBFLIP_AXIS", getattr(Config, "AUG_FRONT_BACK_FLIP_AXIS", 2)))
        except Exception:
            self.gauss_prob = 0.0
            self.gauss_std_mm = 0.0
            self.fb_prob = 0.0
            self.fb_axis = 2

        # sanity
        self.gauss_prob = max(0.0, min(1.0, self.gauss_prob))
        self.fb_prob = max(0.0, min(1.0, self.fb_prob))
        self.gauss_std_mm = max(0.0, self.gauss_std_mm)
        self.fb_axis = int(self.fb_axis)
        if self.fb_axis not in (0, 1, 2):
            self.fb_axis = 2

        self.split_name = split_name
        self.test_protocol = str(test_protocol)
        self.test_per_action = int(test_per_action)
        self.test_seed = int(test_seed)

        # collect file paths under each subject
        self.file_list: List[str] = []
        for sub in self.subjects:
            sub_dir = os.path.join(self.data_root, sub)
            self.file_list.extend(glob.glob(os.path.join(sub_dir, "*")))
        self.file_list = sorted(self.file_list)

        if len(self.file_list) == 0:
            raise FileNotFoundError(
                f"No txt files found. data_root={self.data_root}, subjects={self.subjects}"
            )

        self.seqs: List[np.ndarray] = []        # (T,22,3) mm
        self.seq_actions: List[str] = []        # each seq's action name
        self.seq_paths: List[str] = []          # optional: for debugging
        self.data_idx: List[tuple] = []         # (seq_id, start)

        self._build_sequences()

    @staticmethod
    def _resolve_data_root(data_root: str) -> str:
        """Resolve dataset root robustly for different launch cwd.

        Priority:
          1) as-is path
          2) cwd + data_root
          3) this module's parent directory chain
        """
        if os.path.isabs(data_root) and os.path.exists(data_root):
            return os.path.normpath(data_root)

        module_dir = os.path.dirname(__file__)
        project_root = os.path.normpath(os.path.join(module_dir, "..", ".."))
        candidates = [
            os.path.normpath(data_root),
            os.path.normpath(os.path.join(os.getcwd(), data_root)),
            module_dir,
            os.path.join(module_dir, ".."),
            project_root,
            os.path.join(project_root, "HCMLP复现1"),
            os.path.join(project_root, "data"),
        ]

        for cand in candidates:
            resolved = os.path.normpath(os.path.join(cand, data_root)) if cand not in (data_root, os.path.join(os.getcwd(), data_root)) else os.path.normpath(cand)
            if os.path.exists(resolved):
                return resolved

        return os.path.normpath(data_root)

    @staticmethod
    def _infer_action_from_path(path: str) -> str:
        """
        Infer action name from filename.
        Examples:
          walking_1.txt -> walking
          eating_2.txt  -> eating
        If no trailing number, keep full stem.
        """
        base = os.path.basename(path)
        stem = os.path.splitext(base)[0]  # remove .txt
        parts = stem.split("_")
        if len(parts) >= 2 and parts[-1].isdigit():
            return "_".join(parts[:-1])
        return stem

    @staticmethod
    def _infer_trial_from_path(path: str) -> int:
        stem = os.path.splitext(os.path.basename(path))[0]
        parts = stem.split("_")
        if len(parts) >= 2 and parts[-1].isdigit():
            return int(parts[-1])
        return 1

    @staticmethod
    def _find_indices_256(frame_num1: int, frame_num2: int, seq_len: int, input_n: int = 50) -> Tuple[List[int], List[int]]:
        rng = np.random.RandomState(1234567890)
        t1 = int(frame_num1) - 150
        t2 = int(frame_num2) - 150
        idx1: List[int] = []
        idx2: List[int] = []
        for _ in np.arange(0, 128):
            idx_ran1 = rng.randint(16, t1)
            idx_ran2 = rng.randint(16, t2)
            idx1.append(int(idx_ran1 + 50 - input_n))
            idx2.append(int(idx_ran2 + 50 - input_n))
        return idx1, idx2

    def _build_sequences(self) -> None:
        with torch.no_grad():
            for path in self.file_list:
                try:
                    pose_flat = _read_txt_pose_file(path)  # (T,99)
                    T = pose_flat.shape[0]
                    if T == 0:
                        continue

                    # siMLPe exact
                    pose_info = pose_flat.reshape(T, 33, 3)  # (T,33,3)
                    pose_info[:, :2] = 0.0                   # siMLPe
                    pose_info = pose_info[:, 1:, :]          # remove joint0 => (T,32,3)

                    exp = pose_info.reshape(-1, 3)           # (T*32,3)
                    exp_t = torch.from_numpy(exp).float()
                    rot = expmap2rotmat_torch(exp_t).reshape(T, 32, 3, 3)

                    xyz = rotmat2xyz_torch(rot)              # (T,32,3) mm
                    xyz = xyz[:, self.joints_use, :]         # (T,22,3)
                    xyz_np = xyz.cpu().numpy().astype(np.float32)

                    # siMLPe: sample_rate=2
                    if self.sample_rate > 1:
                        xyz_np = xyz_np[np.arange(0, xyz_np.shape[0], self.sample_rate)]

                    if xyz_np.shape[0] < (self.T_in + self.T_out):
                        continue

                    self.seqs.append(xyz_np)
                    self.seq_actions.append(self._infer_action_from_path(path))
                    self.seq_paths.append(path)

                except Exception as e:
                    # 更清晰的报错信息，方便你定位是哪些文件/哪些维度问题
                    print(f"[WARN] skip file: {path}\n  -> {repr(e)}")
                    continue

                # build window indices
        self.data_idx.clear()

        # ---- paper test protocol: S5, per action 256 subsequences ----
        protocol = self.test_protocol.lower()
        if (self.split_name == "test") and (protocol in {"simlpe_256", "find_indices_256", "srnn_256"}):
            action_trial_to_seq = {}
            for i, path in enumerate(self.seq_paths):
                action_trial_to_seq[(self.seq_actions[i], self._infer_trial_from_path(path))] = i

            actions = [
                "walking", "eating", "smoking", "discussion", "directions",
                "greeting", "phoning", "posing", "purchases", "sitting",
                "sittingdown", "takingphoto", "waiting", "walkingdog",
                "walkingtogether",
            ]
            missing = [a for a in actions if (a, 1) not in action_trial_to_seq or (a, 2) not in action_trial_to_seq]
            if missing:
                raise RuntimeError(f"siMLPe test protocol requires two trials per action, missing={missing}")

            seq_len = self.T_in + self.T_out
            for action in actions:
                seq1 = action_trial_to_seq[(action, 1)]
                seq2 = action_trial_to_seq[(action, 2)]
                starts1, starts2 = self._find_indices_256(
                    self.seqs[seq1].shape[0],
                    self.seqs[seq2].shape[0],
                    seq_len,
                    input_n=self.T_in,
                )
                self.data_idx.extend([(seq1, int(s)) for s in starts1])
                self.data_idx.extend([(seq2, int(s)) for s in starts2])

            print(f"[TestProtocol=siMLPe_256] sampled {len(self.data_idx)} windows total "
                  f"(128 per trial, seed=1234567890).")

        elif (self.split_name == "test") and (protocol == "paper"):
            action_to_candidates = {}  # action -> list[(seq_id,start)]

            for i, seq in enumerate(self.seqs):
                T = seq.shape[0]
                valid = np.arange(0, T - self.T_in - self.T_out + 1, self.window_stride)
                action = self.seq_actions[i]
                if action not in action_to_candidates:
                    action_to_candidates[action] = []
                action_to_candidates[action].extend([(i, int(s)) for s in valid])

            rng = np.random.RandomState(self.test_seed)

            # deterministic order for reproducibility
            for action in sorted(action_to_candidates.keys()):
                cand = action_to_candidates[action]
                if len(cand) == 0:
                    continue

                if len(cand) <= self.test_per_action:
                    chosen = cand
                else:
                    idx = rng.choice(len(cand), self.test_per_action, replace=False)
                    chosen = [cand[j] for j in idx]

                self.data_idx.extend(chosen)

            if len(self.data_idx) == 0:
                raise RuntimeError(
                    "No test windows sampled under paper protocol. "
                    "Check T_in/T_out and your test files."
                )

            # Optional: print sampling stats once
            print(f"[TestProtocol=paper] sampled {len(self.data_idx)} windows total "
                  f"({self.test_per_action} per action, seed={self.test_seed}).")

        else:
            # ---- default sliding windows (train/val or test=sliding) ----
            for i, seq in enumerate(self.seqs):
                T = seq.shape[0]
                valid = np.arange(0, T - self.T_in - self.T_out + 1, self.window_stride)
                self.data_idx.extend([(i, int(s)) for s in valid])

            if len(self.data_idx) == 0:
                raise RuntimeError(
                    "No valid windows generated. Check T_in/T_out, WINDOW_STRIDE, and your data lengths."
                )
    def __len__(self) -> int:
        return len(self.data_idx)

    def __getitem__(self, index: int):
        seq_id, start = self.data_idx[index]
        seq = self.seqs[seq_id]  # (T,22,3) in mm

        win = seq[start: start + self.T_in + self.T_out].copy()  # (T_in+T_out,22,3) mm

        # =========================
        # Data Augmentation (train only)
        # =========================
        if self.augment:
            # (A) time reverse (可选：如果 config 里设为 0 就不会触发)
            if self.aug_p > 0 and (torch.rand(1).item() > (1.0 - self.aug_p)):
                win = win[::-1].copy()

            # (B) Gaussian noise (paper)
            gauss_prob = getattr(self, "gauss_prob", None)
            gauss_std = getattr(self, "gauss_std_mm", None)
            if gauss_prob is None:
                # 兼容旧实例：从 config 读取（MotionDataModule 会传进来更好，但这里兜底）
                gauss_prob = 0.0
                gauss_std = 0.0

            if gauss_prob > 0 and (np.random.rand() < gauss_prob) and gauss_std > 0:
                noise = np.random.normal(loc=0.0, scale=gauss_std, size=win.shape).astype(np.float32)
                win = win + noise

            # (C) front-back flip (paper) —— 默认 Z 轴取负
            fb_prob = getattr(self, "fb_prob", None)
            fb_axis = getattr(self, "fb_axis", None)
            if fb_prob is None:
                fb_prob = 0.0
                fb_axis = 2

            if fb_prob > 0 and (np.random.rand() < fb_prob):
                axis = int(fb_axis)
                if axis not in (0, 1, 2):
                    axis = 2
                win[..., axis] *= -1.0

        # ===== 单位换算：mm -> meters（保持你原工程）=====
        win = win.astype(np.float32) / 1000.0
        if self.normalize:
            shape = win.shape
            flat = win.reshape(-1, shape[1] * shape[2])  # (T, N*3)
            flat = (flat - self.stats_mean) / self.stats_std
            win = flat.reshape(shape).astype(np.float32, copy=False)

        past = win[: self.T_in]                           # (T_in,22,3)
        future = win[self.T_in: self.T_in + self.T_out]   # (T_out,22,3)

        past_t = torch.from_numpy(past).permute(2, 0, 1).contiguous().float()
        future_t = torch.from_numpy(future).permute(2, 0, 1).contiguous().float()
        return past_t, future_t


class MotionDataModule:
    """训练脚本使用的数据模块：按 S 划分 train/val/test。"""

    def __init__(self, config):
        self.config = config
        self.train_set: Optional[Dataset] = None
        self.val_set: Optional[Dataset] = None
        self.test_set: Optional[Dataset] = None

    def setup(self, include_test=True):
        train_subjects = getattr(self.config, "H36M_SUBJECTS_TRAIN", getattr(self.config, "TRAIN_SUBJECTS", ["S1", "S9", "S6", "S7", "S8"]))
        val_subjects = getattr(self.config, "H36M_SUBJECTS_VAL", getattr(self.config, "VAL_SUBJECTS", ["S11"]))
        test_subjects = getattr(self.config, "H36M_SUBJECTS_TEST", getattr(self.config, "TEST_SUBJECTS", ["S5"]))

        common = dict(
            data_root=self.config.DATA_ROOT,
            T_in=self.config.T_IN,
            T_out=self.config.T_OUT,
            window_stride=getattr(self.config, "WINDOW_STRIDE", 1),
            frame_sampling_rate=getattr(self.config, "FRAME_SAMPLING_RATE", 2),
            joints_use=getattr(self.config, "JOINTS_USE"),
        )

        self.train_set = H36MSiMLPeTxtDataset(
            subjects=train_subjects,
            augment=getattr(self.config, "AUGMENT", True),
            aug_time_reverse_prob=getattr(self.config, "AUG_TIME_REVERSE_PROB", 0.0),
            normalize=False,
            stats=None,
            split_name="train",
            test_protocol=getattr(self.config, "TEST_PROTOCOL", "sliding"),
            test_per_action=getattr(self.config, "TEST_PER_ACTION", 256),
            test_seed=getattr(self.config, "TEST_SAMPLE_SEED", 1234),
            **common,
        )

        use_normalize = bool(getattr(self.config, "NORMALIZE", False))
        stats_dict = None
        if use_normalize:
            save_dir = getattr(self.config, "SAVE_DIR", None)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            stats_path = getattr(self.config, "STATS_PATH", None) or os.path.join(
                getattr(self.config, "SAVE_DIR", "."), "data_stats.npz"
            )
            if os.path.exists(stats_path):
                stats_npz = np.load(stats_path)
                stats_dict = {"mean": stats_npz["mean"], "std": stats_npz["std"]}
                if not _stats_are_valid(stats_dict, self.config.N_JOINTS * self.config.COORD_DIM):
                    print(f"[WARN] invalid normalization stats at {stats_path}; recomputing from train set.")
                    stats_dict = _compute_stats_from_seqs(self.train_set.seqs)
                    np.savez(stats_path, mean=stats_dict["mean"], std=stats_dict["std"])
            else:
                stats_dict = _compute_stats_from_seqs(self.train_set.seqs)
                np.savez(stats_path, mean=stats_dict["mean"], std=stats_dict["std"])
            self.config.STATS_PATH = stats_path
            self.train_set.normalize = True
            self.train_set.stats_mean = np.asarray(stats_dict["mean"], dtype=np.float32).reshape(1, -1)
            self.train_set.stats_std = np.maximum(
                np.asarray(stats_dict["std"], dtype=np.float32).reshape(1, -1), 1e-6
            )

        self.val_set = H36MSiMLPeTxtDataset(
            subjects=val_subjects,
            augment=False,
            aug_time_reverse_prob=0.0,
            normalize=use_normalize,
            stats=stats_dict,
            split_name="val",
            **common,
        )

        self.test_set = None
        if not include_test:
            return
        self.test_set = H36MSiMLPeTxtDataset(
            subjects=test_subjects,
            augment=False,
            aug_time_reverse_prob=0.0,
            normalize=use_normalize,
            stats=stats_dict,
            split_name="test",
            test_protocol=getattr(self.config, "TEST_PROTOCOL", "sliding"),
            test_per_action=getattr(self.config, "TEST_PER_ACTION", 256),
            test_seed=getattr(self.config, "TEST_SAMPLE_SEED", 1234),
            **common,
        )

    def _loader_runtime_kwargs(self) -> dict:
        num_workers = int(getattr(self.config, "NUM_WORKERS", 0))
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": True,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = int(getattr(self.config, "PREFETCH_FACTOR", 2))
        return kwargs

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_set,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            **self._loader_runtime_kwargs(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_set,
            batch_size=int(getattr(self.config, "EVAL_BATCH_SIZE", self.config.BATCH_SIZE)),
            shuffle=False,
            drop_last=False,
            **self._loader_runtime_kwargs(),
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_set,
            batch_size=int(getattr(self.config, "EVAL_BATCH_SIZE", self.config.BATCH_SIZE)),
            shuffle=False,
            drop_last=False,
            **self._loader_runtime_kwargs(),
        )
