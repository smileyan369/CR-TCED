# CR-TCED training

Install Python 3.11 or newer, NumPy, and a [PyTorch](https://pytorch.org/get-started/locally/) build for your CUDA environment. The code was used with PyTorch 2.5.1. Run the commands from the indicated directory. Use the [dataset links](../README.md#dataset-access) to obtain the original files under the providers' terms.

## Human3.6M

From `training/h36m`, set `数据集目录` in both [the teacher configuration](h36m/configs/teacher.json) and [the student configuration](h36m/configs/student.json) to the TXT root containing the subject folders `S1`, `S5`, `S6`, `S7`, `S8`, `S9`, and `S11`. The example settings use relative paths from this directory.

The fusion teacher uses pretrained SMCE and LMME reference experts. Set their checkpoint and normalization-statistics paths in the teacher configuration. The original teacher also used an existing fusion checkpoint as its starting point. Set `初始化检查点` to that checkpoint if available, or set it to `null` for a fresh fusion run. The same applies to the optional historical student starting point `学生初始化检查点`. The [S11 temporal prior](h36m/assets/s11-expert-prior.csv) is included.

```bash
python train_teacher.py --config configs/teacher.json
python train_student.py --config configs/student.json
python prepare_cache.py --data-root /path/to/h36m --config configs/balanced.json
python train_balanced.py train --cache /path/printed/by/prepare_cache --config configs/balanced.json
python train_balanced.py evaluate --data-root /path/to/h36m --config configs/balanced.json
```

The cache command prints the generated cache path in the JSON field `cache`. The [balanced configuration](h36m/configs/balanced.json) points to the teacher and student outputs from the commands above. To use externally supplied checkpoints, put them under `checkpoints/` and set `teacher_checkpoint`, `stats`, and `init_checkpoint` accordingly. The final balanced stage assigns equal weight to the first 25 and last 75 forecast frames and evaluates the frozen student on the fixed S5 test windows. The reported score used the archived starting checkpoints. The pretraining and saved historical starting points of the reference experts are outside this release.

## GRAB

From `training/grab`, install `smplx` and `trimesh`. Follow the GRAB and SMPL-X providers' download instructions. Keep the raw GRAB sequence and subject-template directory structure intact. Prepare an archive with 55 joints at 30 Hz.

```bash
python "数据准备/preprocess_grab.py" --raw-dir /path/to/GRAB --smplx-model-dir /path/to/models --split-manifest "数据准备/split_manifest.json" --joint-indices-json "数据准备/joint_indices.json" --target-fps 30 --trim-boundary-frames 30 --output grab_55j_30fps.npz
```

Set the paths to your pretrained reference experts in [the teacher configuration](grab/configs/teacher.json). If a fusion starting checkpoint is available, set its path in `初始化检查点`. The [student configuration](grab/configs/student.json) uses the new fusion teacher's checkpoint and the SMCE backbone.

```bash
python train_teacher.py --config configs/teacher.json
python train_student.py --config configs/student.json
```

The archived continuation uses the external initial student and frozen teacher at `公共依赖/初始学生.pt` and `公共依赖/冻结教师.pt`. The runner checks their hashes and the prepared data against [the archived configuration](grab/配置.json). The S1 temporal prior and S10 window indices are included.

```bash
python "工具/run.py" prepare --data grab_55j_30fps.npz
python "工具/run.py" train --data grab_55j_30fps.npz --group balanced
python "工具/run.py" train --data grab_55j_30fps.npz --group control
python "工具/run.py" finalize --data grab_55j_30fps.npz
```

The repository provides source and evaluation artifacts. Obtain datasets through their providers and supply your own model checkpoints. The siMLPe license notice is included [here](siMLPe-LICENSE.txt).
