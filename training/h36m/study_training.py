"""确定性数据装配与真实训练损失；不改变原模型结构。"""
from __future__ import annotations
import math
import os
import pickle
import random
import shutil
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from study_common import *

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])

def configure_precision(cfg):
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg['tf32'])
    torch.backends.cudnn.allow_tf32 = bool(cfg['tf32'])
    torch.backends.cudnn.benchmark = False

def make_student(cfg, checkpoint=None, device='cpu'):
    from single_student_model import SingleHCMLPStudent
    student = SingleHCMLPStudent()
    path = Path(checkpoint) if checkpoint else project_path(cfg['init_checkpoint'])
    raw = torch.load(path, map_location='cpu', weights_only=False)
    student.load_state_dict(raw['model_state_dict'], strict=True)
    return student.to(device)

def make_teacher(cfg, device='cpu'):
    from cr_tced_model import 改造后TCED
    teacher = 改造后TCED(权重名称=cfg['route'], s11权重路径=str(project_path(cfg['prior'])))
    raw = torch.load(project_path(cfg['teacher_checkpoint']), map_location='cpu', weights_only=False)
    teacher.load_state_dict(raw['model_state_dict'], strict=True)
    stats = normalization_stats(cfg['stats'])
    teacher.set_normalization_stats(stats['mean'], stats['std'])
    teacher.eval().requires_grad_(False)
    return teacher.to(device)

@lru_cache(maxsize=4)
def normalization_stats(relative_path):
    with np.load(project_path(relative_path)) as data:
        return {'mean': data['mean'].copy(), 'std': data['std'].copy()}

def teacher_prediction(teacher, past, cfg):
    # 各专家在eval下无互相依赖；单专家和无蒸馏组省去不使用的前向。
    if cfg['kd_weight'] == 0:
        return None
    if cfg['expert'] == 'LMME-only':
        return teacher.long_branch(past)
    if cfg['expert'] == 'SMCE-only':
        return teacher._norm_btdn(teacher.short_branch(teacher._denorm_bctn(past)))
    return teacher(past)

def loss_components(student, teacher, past, future, cfg):
    from metrics_utils import denormalize_pose, mpjpe, velocity_loss
    from cr_tced_model import 加速度一致性损失, 骨长一致性损失
    stats = normalization_stats(cfg['stats'])
    mean, std = stats['mean'], stats['std']
    pred = denormalize_pose(student(past).permute(0, 2, 1, 3).contiguous(), mean, std)
    truth = denormalize_pose(future, mean, std)
    history = denormalize_pose(past, mean, std)
    loss = cfg['gt_weight'] * mpjpe(pred, truth)
    if cfg['kd_weight']:
        with torch.no_grad():
            target = teacher_prediction(teacher, past, cfg)
            target = denormalize_pose(target.permute(0, 2, 1, 3).contiguous(), mean, std)
        loss = loss + cfg['kd_weight'] * mpjpe(pred, target)
    if cfg['velocity_weight']:
        loss = loss + cfg['velocity_weight'] * velocity_loss(pred, truth)
    if cfg['acc_weight']:
        loss = loss + cfg['acc_weight'] * 加速度一致性损失(pred, truth)
    if cfg['bone_weight']:
        loss = loss + cfg['bone_weight'] * 骨长一致性损失(pred, history)
    return loss

def train_val_manifest(data_root, cfg):
    result = {}
    root = Path(data_root).resolve()
    for subject in cfg['train_subjects'] + cfg['val_subjects']:
        files = sorted((root / subject).glob('*.txt'))
        if len(files) != 30:
            raise RuntimeError(f'{subject}需要30个txt序列，实际{len(files)}')
        for p in files:
            result[p.relative_to(root).as_posix()] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    return result  # 不读取、枚举或哈希S5。

class EpochSampler(Sampler):
    def __init__(self, size, seed=44, epoch=1):
        self.size, self.seed, self.epoch = size, seed, epoch

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + 1000003 * self.epoch)
        return iter((self.epoch, i) for i in torch.randperm(self.size, generator=gen).tolist())

    def __len__(self):
        return self.size

class DeterministicAugmentation(Dataset):
    def __init__(self, base, seed=44):
        self.base, self.seed = base, seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        epoch, index = key
        # 独立于worker、批次完成顺序及进程调度；中断恢复可重复同一epoch。
        seed = (self.seed * 1000000007 + int(epoch) * 1000003 + int(index)) % (2**32)
        old_np, old_torch = np.random.get_state(), torch.get_rng_state()
        try:
            np.random.seed(seed)
            generator = torch.Generator().manual_seed(seed)
            torch.set_rng_state(generator.get_state())
            return self.base[int(index)]
        finally:
            np.random.set_state(old_np); torch.set_rng_state(old_torch)

def loader(dataset, batch, workers, seed, sampler=None, drop_last=False):
    kwargs = dict(batch_size=batch, num_workers=max(0, workers), shuffle=False,
                  sampler=sampler, drop_last=drop_last, pin_memory=torch.cuda.is_available(),
                  generator=torch.Generator().manual_seed(seed))
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **kwargs)

def cache_key(cfg, data_root):
    from thtformer import DataLoader as D
    from thtformer import config as C
    manifest = train_val_manifest(data_root, cfg)
    binding = {'raw_train_val': manifest, 'dataset_source': sha(D.__file__),
               'config_source': sha(C.__file__), 'stats': sha(project_path(cfg['stats'])),
               'cache_builder_source': sha(__file__),
               'data_root': str(Path(data_root).resolve()), 'schema': 1}
    return digest(binding), binding

def build_cache(cfg, data_root, cache_root):
    """每台服务器预处理一次。全部组以mmap共享只读序列，避免重复FK和RAM副本。"""
    from thtformer.DataLoader import H36MSiMLPeTxtDataset, _compute_stats_from_seqs
    from thtformer.config import Config
    key, binding = cache_key(cfg, data_root)
    target = Path(cache_root).resolve() / key
    marker = target / '完成.json'
    if marker.is_file():
        verify_cache(target, binding)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.preparing')
    # 前置缓存步骤单进程执行，遗留未完成目录保留，不覆盖有意义的结果。
    if tmp.exists():
        raise RuntimeError(f'存在未完成缓存，请检查后更换cache-root：{tmp}')
    tmp.mkdir()
    stats = normalization_stats(cfg['stats'])
    stats_dict = {'mean': stats['mean'], 'std': stats['std']}
    meta_summary = {}
    for split, subjects in [('train', cfg['train_subjects']), ('val', cfg['val_subjects'])]:
        ds = H36MSiMLPeTxtDataset(data_root=str(Path(data_root).resolve()), subjects=subjects,
             T_in=50, T_out=100, window_stride=Config.WINDOW_STRIDE, frame_sampling_rate=2,
             joints_use=Config.JOINTS_USE, augment=split == 'train', aug_time_reverse_prob=0.,
             normalize=False, stats=None, split_name=split)
        expected_paths = {str((Path(data_root).resolve() / rel).resolve())
                          for rel in binding['raw_train_val'] if rel.split('/')[0] in subjects}
        if {str(Path(p).resolve()) for p in ds.seq_paths} != expected_paths:
            raise RuntimeError(f'{split}有原始序列未被成功读取；拒绝静默跳过')
        if split == 'train':
            computed = _compute_stats_from_seqs(ds.seqs)
            for k in ('mean', 'std'):
                if not np.allclose(computed[k], stats_dict[k], atol=1e-6, rtol=1e-5):
                    raise RuntimeError(f'当前训练数据计算的{k}与冻结教师统计不符，拒绝混用')
            write(tmp / '训练统计核对.json', {'train_only': True, 'stats_match': True,
                   'max_abs_mean_difference': float(np.max(np.abs(computed['mean'] - stats_dict['mean']))),
                   'max_abs_std_difference': float(np.max(np.abs(computed['std'] - stats_dict['std'])))})
        ds.normalize = True
        ds.stats_mean = np.asarray(stats_dict['mean'], dtype=np.float32).reshape(1, -1)
        ds.stats_std = np.maximum(np.asarray(stats_dict['std'], dtype=np.float32).reshape(1, -1), 1e-6)
        folder = tmp / split; folder.mkdir()
        for i, seq in enumerate(ds.seqs):
            np.save(folder / f'seq_{i:03}.npy', seq, allow_pickle=False)
        np.save(folder / 'indices.npy', np.asarray(ds.data_idx, dtype=np.int64), allow_pickle=False)
        state = {k: v for k, v in vars(ds).items() if k not in ('seqs', 'data_idx')}
        # 缓存只在当前主机由本代码产生，并在读取前校验哈希。
        with (folder / 'metadata.pkl').open('wb') as f:
            pickle.dump(state, f, protocol=5)
        meta_summary[split] = {'sequences': len(ds.seqs), 'windows': len(ds), 'subjects': subjects}
        del ds
    write(tmp / '绑定.json', binding)
    manifest = {p.relative_to(tmp).as_posix(): sha(p) for p in sorted(tmp.rglob('*')) if p.is_file()}
    write(tmp / '完成.json', {'status': 'complete', 'files': manifest, 'datasets': meta_summary})
    if target.exists():
        raise RuntimeError('缓存目标已被其他进程创建')
    os.replace(tmp, target)
    return target

def verify_cache(folder, expected_binding=None):
    folder = Path(folder)
    d = read(folder / '完成.json')
    if d.get('status') != 'complete':
        raise RuntimeError('缓存未完成')
    if expected_binding is not None and read(folder / '绑定.json') != expected_binding:
        raise RuntimeError('缓存与数据/预处理绑定不一致')
    for rel, h in d['files'].items():
        p = (folder / rel).resolve()
        if not p.is_relative_to(folder.resolve()) or sha(p) != h:
            raise RuntimeError(f'缓存损坏：{rel}')
    return d

def cached_dataset(folder, split):
    from thtformer.DataLoader import H36MSiMLPeTxtDataset
    folder = Path(folder) / split
    with (folder / 'metadata.pkl').open('rb') as f:
        state = pickle.load(f)
    ds = H36MSiMLPeTxtDataset.__new__(H36MSiMLPeTxtDataset)
    ds.__dict__.update(state)
    ds.seqs = [np.load(p, mmap_mode='r', allow_pickle=False) for p in sorted(folder.glob('seq_*.npy'))]
    ds.data_idx = np.load(folder / 'indices.npy', mmap_mode='r', allow_pickle=False)
    return ds

@torch.inference_mode()
def validate(student, val_loader, cfg, device):
    from metrics_utils import per_frame_mpjpe_h36m, selected_metrics_from_per_frame, denormalize_pose
    from thtformer.config import Config
    stats = normalization_stats(cfg['stats'])
    student.eval(); total, count = None, 0
    for past, future in val_loader:
        past = past.to(device, non_blocking=True); future = future.to(device, non_blocking=True)
        pred = denormalize_pose(student(past).permute(0, 2, 1, 3).contiguous(), stats['mean'], stats['std'])
        truth = denormalize_pose(future, stats['mean'], stats['std'])
        per = per_frame_mpjpe_h36m(pred, truth, list(Config.JOINTS_USE))
        total = per * len(past) if total is None else total + per * len(past)
        count += len(past)
    if count == 0:
        raise RuntimeError('验证集为空')
    return selected_metrics_from_per_frame(total / count)
