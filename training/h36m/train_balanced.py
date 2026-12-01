"""历史对应学生各追加10轮平衡KD；固定训练量，S11诊断，冻结后统一S5。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import study_training as T
from study_common import ROOT, read, write, sha, digest, now
from student_losses import student_loss
from distillation_support import validate, save_pt
from paper_windows import 保存测试窗口

@torch.no_grad()
def targets(teacher, past, configs):
    """一次两分支前向；用原权重策略重组，保持原归一化空间融合运算。"""
    from metrics_utils import denormalize_pose
    stats = T.normalization_stats(next(iter(configs.values()))['stats'])
    branches = teacher(past, return_branches=True)
    raw_past = teacher._denorm_bctn(past)
    saved_name = teacher.路由策略.名称
    outputs = {}
    try:
        for gid, c in configs.items():
            if c['expert'] == 'SMCE-only':
                pred = branches['short']
            elif c['expert'] == 'LMME-only':
                pred = branches['long']
            elif c['route'] == 'CR-TES':
                pred = branches['pred']
            else:
                teacher.路由策略.名称 = c['route']
                w, _ = teacher.路由策略.权重(raw_past)
                w = w[:, :, None, None]
                pred = w * branches['short'] + (1 - w) * branches['long']
            outputs[gid] = denormalize_pose(pred.permute(0, 2, 1, 3).contiguous(), stats['mean'], stats['std']).detach()
    finally:
        teacher.路由策略.名称 = saved_name
    return outputs


def contract(c, cache):
    return {'config': c, 'dependencies': {key: sha(ROOT / c[key]) for key in
            ('init_checkpoint', 'teacher_checkpoint', 'stats', 'prior')},
            'cache_sha256': sha(Path(cache) / '完成.json'),
            'sources': {str(p.relative_to(ROOT)): sha(p) for p in
                        [Path(__file__), ROOT/'student_losses.py', ROOT/'distillation_support.py', Path(T.__file__)]},
            'torch': torch.__version__, 'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}


def train(args):
    torch.set_num_threads(args.threads)
    gids = ['full']
    common = read(args.config)
    configs = {'full': common}
    T.seed_all(44)
    T.configure_precision(common)
    device = torch.device(args.device)
    if not args.smoke and device.type != 'cuda':
        raise RuntimeError('正式补训要求CUDA；CPU仅基础检查')
    if args.smoke and Path(args.output).resolve() == (ROOT / 'runs/balanced').resolve():
        raise RuntimeError('Smoke output must be isolated')
    cache = Path(args.cache)
    manifest = T.verify_cache(cache)
    assert manifest['datasets']['train']['subjects'] == common['train_subjects']
    assert manifest['datasets']['val']['subjects'] == ['S11']
    assert read(cache/'绑定.json')['stats'] == sha(ROOT/common['stats'])
    stats = T.normalization_stats(common['stats'])
    from metrics_utils import denormalize_pose
    real = lambda x: denormalize_pose(x, stats['mean'], stats['std'])
    ds = T.cached_dataset(cache, 'train'); val = T.cached_dataset(cache, 'val')
    sampler = T.EpochSampler(len(ds), 44)
    loader = T.loader(T.DeterministicAugmentation(ds, 44), args.smoke_batch if args.smoke else 768,
                      args.workers, 44, sampler, True)
    vl = T.loader(val, args.smoke_batch if args.smoke else 256, args.val_workers, 44)
    teacher = T.make_teacher(common, device).eval().requires_grad_(False)
    objects = {}
    for gid in gids:
        c = configs[gid]; folder = Path(args.output)
        for name in ('数据', '模型', '日志'):
            (folder/name).mkdir(parents=True, exist_ok=True)
        bound = contract(c, cache); h = digest(bound)
        bp = folder/'数据/运行绑定.json'
        if bp.exists():
            assert read(bp) == bound, gid
        else:
            write(bp, bound)
        shutil.copy2(ROOT/c['stats'], folder/'模型/data_stats.npz')
        m = T.make_student(c, device=device)
        opt = torch.optim.Adam(m.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=.96)
        last = folder/'模型/最后检查点.pt'
        if last.exists():
            st = torch.load(last, map_location=device, weights_only=False)
            assert st['contract_hash'] == h
            m.load_state_dict(st['model_state_dict'], strict=True)
            opt.load_state_dict(st['optimizer_state_dict']); sch.load_state_dict(st['scheduler_state_dict'])
        else:
            initial = validate({gid:m}, vl, stats, device, 1 if args.smoke else None)[gid]
            st = {'epoch': 0, 'baseline': initial, 'history': [], 'contract_hash': h, 'config': c}
            write(folder/'数据/初始S11.json', initial)
        objects[gid] = dict(model=m, optimizer=opt, scheduler=sch, state=st, folder=folder)
    stop = args.smoke_epochs if args.smoke else 10
    while any(o['state']['epoch'] < stop for o in objects.values()):
        epoch = min(o['state']['epoch'] for o in objects.values() if o['state']['epoch'] < stop) + 1
        active = {g:o for g,o in objects.items() if o['state']['epoch'] == epoch-1}
        sampler.epoch = epoch
        for o in active.values():
            o['model'].train()
        sums = {g:torch.zeros((), device=device) for g in active}
        start = time.monotonic(); seen = 0; steps = 0
        for bi, (past, future) in enumerate(loader, 1):
            past, future = past.to(device), future.to(device)
            truth, history = real(future), real(past)
            target = targets(teacher, past, {g:configs[g] for g in active})
            for gid, o in active.items():
                opt = o['optimizer']; opt.zero_grad(set_to_none=True)
                pred = real(o['model'](past).permute(0,2,1,3).contiguous())
                loss, _ = student_loss(pred, truth, target[gid], history, configs[gid])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss '+gid)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(o['model'].parameters(), 1., error_if_nonfinite=True)
                opt.step(); sums[gid] += loss.detach()*len(past)
            seen += len(past); steps += 1
            if bi == 1 or bi % 25 == 0:
                if device.type == 'cuda': torch.cuda.synchronize()
                progress = {'at':now(), 'epoch':epoch, 'batch':bi, 'groups':list(active), 'seconds':time.monotonic()-start}
                write(Path(args.output)/'队列/进度.json', progress); print(json.dumps(progress), flush=True)
            if bi >= (args.smoke_steps if args.smoke else common['max_batches']):
                break
        if not args.smoke:
            assert steps == 212 and seen == 162816, (steps, seen)
        if device.type == 'cuda': torch.cuda.synchronize()
        train_seconds = time.monotonic()-start
        metrics = validate({g:o['model'] for g,o in active.items()}, vl, stats, device, 1 if args.smoke else None)
        for gid, o in active.items():
            o['scheduler'].step(); st=o['state']
            st['history'].append({'epoch':epoch, 'steps':steps, 'seen':seen, 'loss':float(sums[gid]/seen),
                                 'validation':metrics[gid], 'cohort_train_seconds':train_seconds,
                                 'cohort_train_validation_seconds':time.monotonic()-start,
                                 'timing_note':'共享教师的整组墙钟，不是单模型独立GPU耗时'})
            st.update(epoch=epoch, model_state_dict=o['model'].state_dict(), optimizer_state_dict=o['optimizer'].state_dict(),
                      scheduler_state_dict=o['scheduler'].state_dict())
            save_pt(o['folder']/'模型/最后检查点.pt', st)
            write(o['folder']/'数据/训练指标.json', st['history'])
            print(json.dumps({'group':gid, 'epoch':epoch, 'short':metrics[gid]['short_mm'],
                              'long':metrics[gid]['long_mm'], 'overall':metrics[gid]['overall_mm']}), flush=True)
    for gid, o in objects.items():
        folder = o['folder']; st=o['state']
        assert st['epoch'] == stop
        shutil.copy2(folder/'模型/最后检查点.pt', folder/'模型/采用学生模型.pt')
        write(folder/'数据/训练冻结.json', {'status':'smoke_only' if args.smoke else 'training_complete',
              'epoch':stop, 'model_sha256':sha(folder/'模型/采用学生模型.pt'),
              'stats_sha256':sha(folder/'模型/data_stats.npz'), 'config_sha256':sha(args.config),
              'contract_hash':st['contract_hash'], 'test_subjects_loaded_during_training':[], 'at':now()})


@torch.inference_mode()
def evaluate(config, data_root, output, device='cuda'):
    torch.set_num_threads(2)
    c = read(config)
    folder = Path(output)
    modelpath = folder/'模型/采用学生模型.pt'
    frozen=read(folder/'数据/训练冻结.json')
    assert frozen['status']=='training_complete' and frozen['epoch']==10
    assert frozen['model_sha256']==sha(modelpath) and frozen['stats_sha256']==sha(folder/'模型/data_stats.npz')
    assert frozen['config_sha256']==sha(config)
    dest=folder/'数据/S5最终测试结果.json'
    if dest.exists():
        result=read(dest); assert result['模型哈希']==sha(modelpath)
        for rel,h in result['artifacts'].items(): assert sha(folder/rel)==h
        return result
    T.seed_all(1234); T.configure_precision(c)
    from thtformer.DataLoader import H36MSiMLPeTxtDataset
    from thtformer.config import Config
    from metrics_utils import denormalize_pose,expand_22_to_32,apply_h36m_joint_rule,selected_metrics_from_per_frame
    provenance=ROOT/'assets'; data_root=Path(data_root)
    raw=read(provenance/'S5原始数据哈希.json')
    assert len(raw)==30
    for rel,rec in raw.items(): assert sha(data_root/rel)==rec['sha256']
    stats=np.load(folder/'模型/data_stats.npz')
    ds=H36MSiMLPeTxtDataset(data_root=str(data_root),subjects=['S5'],T_in=50,T_out=100,
        window_stride=1,frame_sampling_rate=2,joints_use=Config.JOINTS_USE,
        augment=False,aug_time_reverse_prob=0.,normalize=True,stats={'mean':stats['mean'],'std':stats['std']},
        split_name='test',test_protocol='paper',test_per_action=256,test_seed=1234)
    assert len(ds)==3840
    保存测试窗口(ds,data_root,folder/'数据')
    assert read(folder/'数据/S5测试窗口.json')==read(provenance/'S5测试窗口.json')
    shutil.copy2(provenance/'S5测试窗口.json',folder/'数据/S5测试窗口.json')
    window_sha=sha(folder/'数据/S5测试窗口.json')
    model=T.make_student(c,checkpoint=modelpath,device=device).eval()
    loader=T.loader(ds,256 if device=='cuda' else 64,0,1234)
    parts=[]; start=time.monotonic()
    for past,future in loader:
        past,future=past.to(device),future.to(device)
        pred=denormalize_pose(model(past).permute(0,2,1,3).contiguous(),stats['mean'],stats['std'])
        truth=denormalize_pose(future,stats['mean'],stats['std'])
        a=apply_h36m_joint_rule(expand_22_to_32(pred,list(Config.JOINTS_USE)))
        b=apply_h36m_joint_rule(expand_22_to_32(truth,list(Config.JOINTS_USE)))
        parts.append((torch.linalg.vector_norm(a-b,dim=1).mean(dim=2)*1000).cpu().numpy())
    error=np.concatenate(parts); assert error.shape==(3840,100) and np.isfinite(error).all()
    per=error.astype(np.float64).mean(0)
    np.savez_compressed(folder/'数据/S5逐样本逐帧误差.npz',error_mm=error)
    reference=read(provenance/'S11零速度参考.json');r=np.asarray(reference['per_frame_mm']);assert np.all(r>0)
    result={'状态':'完成','样本数':3840,'测试受试者':['S5'],'指标毫米':selected_metrics_from_per_frame(torch.from_numpy(per)/1000.),
            'Q':float((per/r).mean()),'Q定义':'mean(E(t)/R_S11_zero(t))，100帧等权',
            '模型哈希':sha(modelpath),'测试窗口哈希':window_sha,'参考哈希':sha(provenance/'S11零速度参考.json'),
            'epoch':10,'device':device,'precision':'fp32','seconds':time.monotonic()-start,
            'scope':c['scope'],'at':now(),
            'artifacts':{rel:sha(folder/rel) for rel in ['模型/采用学生模型.pt','模型/data_stats.npz',
                          '数据/训练冻结.json','数据/S5测试窗口.json','数据/S5逐样本逐帧误差.npz']}}
    write(dest,result)
    print(json.dumps({'evaluated':c['id'],'mpjpe':float(per.mean()),'Q':result['Q']},ensure_ascii=False),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("--config", default=str(ROOT / "configs/balanced.json"))
    parser.add_argument("--cache")
    parser.add_argument("--data-root")
    parser.add_argument("--output", default=str(ROOT / "runs/balanced"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-batch", type=int, default=4)
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--smoke-epochs", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "train":
        if not args.cache:
            parser.error("train requires --cache")
        train(args)
    else:
        if not args.data_root:
            parser.error("evaluate requires --data-root")
        evaluate(args.config, args.data_root, args.output, args.device)


if __name__ == "__main__":
    main()
