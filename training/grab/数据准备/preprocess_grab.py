#!/usr/bin/env python3
"""Convert licensed GRAB SMPL-X parameters to a 55-joint 30-FPS pose archive.

The preprocessing protocol is explicit: it uses a reviewed sequence manifest, the
first 55 canonical SMPL-X joints, subject-specific templates from GRAB, and
boundary trimming before window generation. It never silently substitutes a
neutral body shape for a GRAB subject.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def read_manifest(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {"train", "val", "test"}
    if set(payload) != expected:
        raise ValueError(f"Split manifest must contain exactly {sorted(expected)}")
    assignment: dict[str, str] = {}
    for split, ids in payload.items():
        for seq_id in ids:
            normalized = str(seq_id).replace("\\", "/")
            if normalized in assignment:
                raise ValueError(f"Sequence appears in more than one split: {normalized}")
            assignment[normalized] = split
    return assignment


def read_mapping(path: Path) -> tuple[list[int], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    indices = payload.get("indices")
    if not isinstance(indices, list) or len(indices) != 55 or len(set(indices)) != 55:
        raise ValueError("joint_indices.json must provide exactly 55 unique verified SMPL-X joint indices")
    return [int(item) for item in indices], str(payload.get("name", "smplx_first_55"))


def unwrap(value):
    return value.item() if isinstance(value, np.ndarray) and value.dtype == object and value.shape == () else value


def sequence_parameters(path: Path):
    archive = np.load(path, allow_pickle=True)
    if "body" not in archive.files:
        raise KeyError(f"{path} has no 'body' entry")
    body = unwrap(archive["body"])
    if not isinstance(body, dict):
        raise TypeError(f"{path} body entry is not a dictionary")
    params = unwrap(body.get("params", body))
    if not isinstance(params, dict):
        raise TypeError(f"{path} body params are not a dictionary")
    template_ref = body.get("vtemp")
    if not isinstance(template_ref, str) or not template_ref:
        raise KeyError(f"{path} has no usable subject template reference in body['vtemp']")
    gender = str(unwrap(archive["gender"])) if "gender" in archive.files else "neutral"
    frame_rate = int(unwrap(archive["framerate"])) if "framerate" in archive.files else 120
    return params, gender.lower(), frame_rate, template_ref.replace("\\", "/")


def to_tensor(value, frames: int, device: torch.device) -> torch.Tensor:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = np.broadcast_to(array[None], (frames, *array.shape)).copy()
    if array.shape[0] == 1 and frames > 1:
        array = np.repeat(array, frames, axis=0)
    if array.shape[0] != frames:
        raise ValueError(f"Parameter frame count {array.shape[0]} does not match transl frame count {frames}")
    return torch.from_numpy(array).to(device)


def resolve_smplx_root(path: Path) -> Path:
    nested = path / "models"
    root = nested if (nested / "smplx").is_dir() else path
    if not (root / "smplx").is_dir():
        raise FileNotFoundError(f"Could not find SMPL-X model directory under {path}")
    return root


def load_subject_template(raw_dir: Path, template_ref: str, device: torch.device, cache: dict[str, torch.Tensor]) -> torch.Tensor:
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("Install trimesh before preprocessing: pip install trimesh") from exc
    template_path = raw_dir / Path(template_ref)
    cache_key = str(template_path.resolve())
    if cache_key in cache:
        return cache[cache_key]
    if not template_path.is_file():
        raise FileNotFoundError(
            f"Missing subject template {template_path}. Extract the official GRAB object_meshes.zip "
            "into the raw directory so that tools/subject_meshes is available."
        )
    mesh = trimesh.load(template_path, process=False, maintain_order=True)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    if vertices.shape != (10475, 3):
        raise ValueError(f"Unexpected template shape {vertices.shape} in {template_path}; expected (10475, 3)")
    value = torch.from_numpy(vertices).to(device)
    cache[cache_key] = value
    return value


def convert_one(path: Path, raw_dir: Path, smplx_dir: Path, joint_indices: list[int], target_fps: int, batch_size: int, trim_frames: int, device: torch.device, model_cache: dict, template_cache: dict):
    try:
        import smplx
    except ImportError as exc:
        raise RuntimeError("Install the official smplx package before preprocessing: pip install smplx") from exc
    params, gender, source_fps, template_ref = sequence_parameters(path)
    if "transl" not in params:
        raise KeyError(f"{path} has no transl parameter")
    frames = int(np.asarray(params["transl"]).shape[0])
    if source_fps % target_fps:
        raise ValueError(f"Cannot evenly resample {path}: {source_fps} FPS to {target_fps} FPS")
    frame_indices = np.arange(0, frames, source_fps // target_fps, dtype=np.int64)
    if trim_frames:
        if len(frame_indices) <= 2 * trim_frames:
            raise ValueError(f"{path} is too short after 30-FPS sampling for {trim_frames}-frame boundary trimming")
        frame_indices = frame_indices[trim_frames:-trim_frames]
    hand_dim = int(np.asarray(params["left_hand_pose"]).shape[-1]) if "left_hand_pose" in params else 45
    if "right_hand_pose" in params and int(np.asarray(params["right_hand_pose"]).shape[-1]) != hand_dim:
        raise ValueError(f"Mismatched left/right hand parameter dimensions in {path}")
    if not 1 <= hand_dim <= 45:
        raise ValueError(f"Unsupported hand parameter dimension {hand_dim} in {path}")
    model_key = (gender, hand_dim, batch_size, str(device))
    if model_key not in model_cache:
        model_cache[model_key] = smplx.create(
            str(resolve_smplx_root(smplx_dir)), model_type="smplx", gender=gender,
            use_pca=hand_dim < 45, num_pca_comps=hand_dim, batch_size=batch_size,
        ).to(device).eval()
    model = model_cache[model_key]
    template = load_subject_template(raw_dir, template_ref, device, template_cache)
    if tuple(model.v_template.shape) != tuple(template.shape):
        raise ValueError(f"Template shape {tuple(template.shape)} does not match SMPL-X model {tuple(model.v_template.shape)}")
    model.v_template.data.copy_(template)
    accepted = {"transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose", "betas", "expression"}
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frame_indices), batch_size):
            selected_frames = frame_indices[start:start + batch_size]
            valid_frames = len(selected_frames)
            kwargs = {}
            for key in accepted.intersection(params):
                value = np.asarray(params[key])
                selected = value[selected_frames] if value.ndim > 1 and value.shape[0] == frames else value
                kwargs[key] = to_tensor(selected, len(selected_frames), device)
            if "betas" not in kwargs:
                kwargs["betas"] = torch.zeros(
                    (len(selected_frames), int(model.betas.shape[1])),
                    dtype=template.dtype,
                    device=device,
                )
            if valid_frames < batch_size:
                for key, value in kwargs.items():
                    kwargs[key] = torch.cat(
                        [value, value[-1:].expand(batch_size - valid_frames, *value.shape[1:])], dim=0
                    )
            output = model(return_verts=False, **kwargs)
            if output.joints.shape[1] <= max(joint_indices):
                raise ValueError(f"SMPL-X output has {output.joints.shape[1]} joints, mapping requires index {max(joint_indices)}")
            chunks.append(output.joints[:valid_frames, joint_indices, :].detach().cpu().numpy().astype(np.float32))
    parents = model.parents.detach().cpu().numpy().astype(np.int64)
    edges = np.asarray([(int(parents[index]), index) for index in joint_indices if index > 0 and int(parents[index]) in joint_indices], dtype=np.int64)
    return np.concatenate(chunks, axis=0), edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--smplx-model-dir", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--joint-indices-json", required=True)
    parser.add_argument("--output", default="processed/grab_55j_30fps.npz")
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--trim-boundary-frames", type=int, default=30)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-sequences", type=int, default=0)
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir).resolve()
    manifest = read_manifest(Path(args.split_manifest))
    indices, mapping_name = read_mapping(Path(args.joint_indices_json))
    files = sorted(raw_dir.rglob("*.npz"))
    selected = [(path, path.relative_to(raw_dir).as_posix()) for path in files if path.relative_to(raw_dir).as_posix() in manifest]
    if args.max_sequences:
        selected = selected[:args.max_sequences]
    if not selected:
        raise RuntimeError("No raw GRAB .npz files matched the supplied split manifest")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    sequences: list[np.ndarray] = []; splits: list[str] = []; actions: list[str] = []; ids: list[str] = []
    model_cache: dict = {}; template_cache: dict[str, torch.Tensor] = {}; bone_edges = None
    for number, (path, seq_id) in enumerate(selected, 1):
        pose, current_edges = convert_one(path, raw_dir, Path(args.smplx_model_dir), indices, args.target_fps, args.batch_size, args.trim_boundary_frames, device, model_cache, template_cache)
        if bone_edges is None:
            bone_edges = current_edges
        elif not np.array_equal(bone_edges, current_edges):
            raise RuntimeError("SMPL-X kinematic edges changed between sequences")
        sequences.append(pose); splits.append(manifest[seq_id]); actions.append(path.stem.split("_")[1] if "_" in path.stem else "unknown"); ids.append(seq_id)
        print(f"[{number}/{len(selected)}] {seq_id}: {pose.shape}", flush=True)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, sequences=np.asarray(sequences, dtype=object), splits=np.asarray(splits), actions=np.asarray(actions), sequence_ids=np.asarray(ids), unit=np.asarray("m"), joint_mapping=np.asarray(mapping_name), bone_edges=bone_edges, protocol=np.asarray("GRAB: S2-S9 train, S1 val, S10 test; 30 FPS; 30-frame boundary trim"))
    print(output.resolve())


if __name__ == "__main__":
    main()
