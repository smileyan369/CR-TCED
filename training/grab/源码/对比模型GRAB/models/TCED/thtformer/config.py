import os
import torch


def _find_project_root() -> str:
    """Start from HCMLP复现1 and walk upwards until data/h36m/h36m is found."""
    current_dir = os.path.normpath(os.path.join(os.path.abspath(os.path.dirname(__file__)), ".."))
    fallback = os.path.normpath(os.path.join(current_dir, ".."))

    for _ in range(10):
        candidate = os.path.normpath(current_dir)
        data_dir = os.path.join(candidate, "data", "h36m", "h36m")
        if os.path.isdir(data_dir):
            return candidate
        parent_dir = os.path.dirname(candidate)
        if parent_dir == candidate:
            break
        current_dir = parent_dir

    return fallback


class Config:
    ROOT_DIR = _find_project_root()
    EXP_DIR = os.path.normpath(os.path.join(os.path.abspath(os.path.dirname(__file__)), ".."))

    # ================= Dataset / Protocol =================
    DATASET = "txt"
    DATA_ROOT = os.path.join(ROOT_DIR, "data", "h36m", "h36m")
    NPZ_KEY = "poses3d"
    COORD_DIM = 3

    REMOVE_GLOBAL_ROT = False
    ROT_LEFT_ORIG = 6
    ROT_RIGHT_ORIG = 1
    UP_AXIS = 1

    JOINTS_USE = [2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 21, 22, 25, 26, 27, 29, 30]
    N_JOINTS = len(JOINTS_USE)
    ROOT_JOINT_ORIG = 0
    ROOT_JOINT = 0
    PARTS_LIST = [
        [9, 10, 11],
        [8],
        [12, 13, 14, 15, 16],
        [17, 18, 19, 20, 21],
        [4, 5, 6, 7],
        [0, 1, 2, 3],
    ]

    T_IN = 50
    T_OUT = 100
    TERM_LENGTHS = (10, 15, 25, 50)
    EVAL_TIMESTAMPS_MS = (80, 400, 560, 1000, 1400, 2000, 3000, 4000)
    BASE_FPS = 50.0
    FRAME_SAMPLING_RATE = 2
    EVAL_FPS = 25
    WINDOW_STRIDE = 1

    H36M_SUBJECTS_TRAIN = ["S1", "S9", "S6", "S7", "S8"]
    H36M_SUBJECTS_VAL = ["S11"]
    H36M_SUBJECTS_TEST = ["S5"]
    TRAIN_SUBJECTS = H36M_SUBJECTS_TRAIN
    VAL_SUBJECTS = H36M_SUBJECTS_VAL
    TEST_SUBJECTS = H36M_SUBJECTS_TEST
    H36M_ACTIONS = None

    TEST_PROTOCOL = "simlpe_256"
    TEST_PER_ACTION = 256
    TEST_SAMPLE_SEED = 1234567890
    TEST_CANDIDATE_STRIDE = 1
    TEST_NUM_SUBSEQ_PER_ACTION = 256
    TEST_SAMPLE_STRATEGY = "uniform"
    TEST_SEED = 42

    NORMALIZE = True
    STATS_PATH = None

    # ================= Paper-aligned Data Augmentation =================
    AUGMENT = True
    AUG_NOISE_PROB = 0.5
    AUG_NOISE_STD = 2.0
    AUG_FBFLIP_PROB = 0.5
    AUG_FBFLIP_AXIS = 2
    AUG_TIME_REVERSE_PROB = 0.0

    # ================= Loss =================
    MOTION_INTERVALS = (4, 8, 12, 16)
    LOSS_TERM_WEIGHTS = (4.0, 2.0, 1.0, 1.0)
    MTUP_LOSS_MODE = "segments"  # "segments" matches final concatenation; "cumulative" supervises full heads.
    LOSS_COORD_SPACE = "real"    # "real" computes MPJPE/MotionLoss after denormalization; "normalized" uses model space.
    BEST_METRIC = "val_mpjpe_real"
    # Paper Eq.(16): MPJPE + MotionLoss (no extra scaling)
    LAMBDA_MOTION = 1.0

    # ================= Paper-aligned Training =================
    BATCH_SIZE = 128
    EVAL_BATCH_SIZE = 512
    GRAD_ACCUM_STEPS = 1
    EPOCHS = 100
    LEARNING_RATE = 1e-4
    PATIENCE = 10
    WEIGHT_DECAY = 0.0
    GRADIENT_CLIP_NORM = 1.0
    LR_STEP_SIZE = 4
    LR_GAMMA = 0.96

    # ================= Model =================
    C = 16
    E_EDGES = 6
    AHMP_LAYERS = 8

    # ================= Paths =================
    SAVE_DIR = os.path.join(EXP_DIR, "checkpoints")
    STATS_PATH = os.path.join(SAVE_DIR, "data_stats.npz")
    BEST_MODEL_PATH = f"{SAVE_DIR}/best_model.pth"
    CHECKPOINT_PATH = f"{SAVE_DIR}/checkpoint_epoch_{{}}.pth"
    METRICS_JSON_PATH = f"{SAVE_DIR}/training_metrics.json"
    METRICS_PLOT_PATH = f"{SAVE_DIR}/training_metrics.png"
    GAP_COMPARISON_PLOT_PATH = f"{SAVE_DIR}/hcmlp_gap_comparison.png"

    PAPER_HCMLP_MPJPE = (9.5, 56.9, 75.4, 108.2, 127.1, 145.5, 164.3, 174.4)

    # ================= Reproducibility =================
    RANDOM_SEED = 42

    # ================= Runtime =================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_THREADS = 1
    NUM_WORKERS = 12
    PREFETCH_FACTOR = 8
    PRINT_INTERVAL = 50
    USE_AMP = False
    AMP_DTYPE = "bf16"
    USE_GRADIENT_CLIP = False

    @staticmethod
    def ensure_dirs():
        os.makedirs(Config.SAVE_DIR, exist_ok=True)
