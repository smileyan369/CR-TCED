"""Frozen GRAB paired continuation, teacher cache, diagnostics and final evaluation."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

STUDY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDY/'源码'), str(STUDY/'源码/对比模型GRAB/common')]
from model_adapters import SMCEAdapter, LMMEAdapter
from grab_data import GrabWindowDataset, read_dataset_metadata
from grab_teacher import 最新GRABCRTCED
from paper_metrics import evaluate_all, velocity_loss, acceleration_loss, bone_loss

GROUPS = {'balanced': '01_CR-TCED平衡蒸馏', 'control': '02_普通目标同预算续训', 'baseline': '00_原学生复测'}


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp'); torch.save(v, tmp); tmp.replace(p)


def cfg():
    return read(STUDY/'配置.json')


def folder(g):
    return STUDY/GROUPS[g]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all([t.cpu() for t in s['cuda']])


def contract():
    files = [*sorted((STUDY/'工具').glob('*.py')), *sorted((STUDY/'源码').rglob('*.py')),
             *sorted((STUDY/'公共依赖').glob('*'))]
    return {'config': cfg(), 'sources': {p.relative_to(STUDY).as_posix(): sha(p) for p in files if p.is_file()}}


def verify_sources():
    c = cfg()
    assert sha(STUDY/'公共依赖/初始学生.pt') == c['initial_sha256']
    assert sha(STUDY/'公共依赖/冻结教师.pt') == c['teacher_sha256']
    for rel, row in read(STUDY/'公共依赖/来源清单.json').items():
        assert sha(STUDY/rel) == row['sha256'], rel


def student(device):
    model = SMCEAdapter(55, 30, 30)
    state = torch.load(STUDY/'公共依赖/初始学生.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model_state_dict'], strict=True)
    assert sum(p.numel() for p in model.parameters()) == cfg()['student_parameters']
    return model.to(device)


def teacher(device):
    model = 最新GRABCRTCED(SMCEAdapter(55, 30, 30), LMMEAdapter(55, 30, 30), 30,
                         STUDY/'公共依赖/S1先验.csv', .15)
    state = torch.load(STUDY/'公共依赖/冻结教师.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model_state_dict'], strict=True)
    return model.to(device).eval().requires_grad_(False)


def dataset(path, split):
    c = cfg()
    ds = GrabWindowDataset(path, split, 30, 30, c[split+'_stride'], 55)
    assert ds.unit == 'm' and len(ds) == c['expected_windows'][split]
    for ident, s in zip(ds.sequence_ids, ds.splits):
        assert str(ident).split('/')[0].lower() in c[{'train':'train_subjects', 'val':'val_subjects', 'test':'test_subjects'}[str(s)]]
    return ds


def windows(ds):
    return [(str(ds.sequence_ids[i]), int(start)) for i, start in ds.windows]


def loader(ds, batch, shuffle=False, workers=0, generator=None):
    # Keep sampler RNG independent of worker startup: restarting at an epoch boundary
    # must not consume an additional shuffle seed when persistent workers are recreated.
    sampler = RandomSampler(ds, generator=generator) if shuffle else None
    worker_rng = torch.Generator().manual_seed(cfg()['seed']+100)
    return DataLoader(ds, batch_size=batch, shuffle=False, sampler=sampler, num_workers=workers,
                      persistent_workers=bool(workers), pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle, generator=worker_rng)


def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()


def loss_fn(pred, truth, target, past, edges, variant):
    assert pred.shape == truth.shape == target.shape and not target.requires_grad
    c = cfg(); k = c['short_frames']
    error = torch.linalg.vector_norm(pred-target, dim=-1).mean(dim=2)
    kd = .5*error[:, :k].mean() + .5*error[:, k:].mean() if variant == 'balanced' else error.mean()
    if variant not in ('balanced', 'control'): raise ValueError(variant)
    terms = {'gt': c['gt_weight']*torch.linalg.vector_norm(pred-truth, dim=-1).mean(),
             'kd': c['kd_weight']*kd, 'velocity': c['velocity_weight']*velocity_loss(pred, truth),
             'acceleration': c['acc_weight']*acceleration_loss(pred, truth),
             'bone': c['bone_weight']*bone_loss(pred, past, edges)}
    return sum(terms.values()), terms


def optimizer_for(model):
    c = cfg()
    opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=c['scheduler_step'], gamma=c['scheduler_gamma'])
    return opt, sched


def eval_model(model, ds, path, device, samples_path=None):
    c = cfg(); edges = torch.as_tensor(read_dataset_metadata(path)['bone_edges'], device=device, dtype=torch.long)
    dl = loader(ds, c['eval_batch_size'], workers=c['eval_workers'] if str(device).startswith('cuda') else 0)
    parts = []
    # Preserve the archived official metrics; collect per-sample error in the same pass.
    future_slot = {}
    class CapturingLoader:
        def __iter__(self):
            for batch in dl:
                future_slot['truth'] = batch['future']
                yield batch
    def capture(net, past):
        pred = net(past)
        if samples_path is not None:
            truth = future_slot['truth'].to(device, non_blocking=True)
            parts.append((torch.linalg.vector_norm(pred-truth, dim=-1).mean(dim=2)*1000).cpu().numpy())
        return pred
    metrics = evaluate_all(model, CapturingLoader(), capture, torch.device(device), 1000., edges)
    if samples_path is not None:
        arr = np.concatenate(parts)
        assert arr.shape == (len(ds), 30) and np.isfinite(arr).all()
        assert abs(float(arr.mean(dtype=np.float64))-metrics['mpjpe_avg_mm']) < .001
        np.savez_compressed(samples_path, error_mm=arr, windows=np.array(windows(ds), dtype=str),
                            actions=np.array([str(ds.actions[i]) for i, _ in ds.windows]))
    return metrics


def smoke(args):
    c = cfg(); seed_all(c['seed']); verify_sources(); started = time.monotonic()
    ds = dataset(args.data, 'train'); batch = next(iter(loader(ds, args.batch)))
    x, y = (batch[k].to(args.device) for k in ('past', 'future'))
    edges = torch.as_tensor(read_dataset_metadata(args.data)['bone_edges'], device=args.device, dtype=torch.long)
    if args.device == 'cuda': torch.cuda.reset_peak_memory_stats()
    t = teacher(args.device)
    with torch.no_grad(): target = t(x)
    assert target.shape == y.shape and torch.isfinite(target).all()
    assert all(not p.requires_grad for p in t.parameters())
    del t
    if args.device == 'cuda': torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = student(args.device); opt, sched = optimizer_for(m)
    m.train(); loss, terms = loss_fn(m(x), y, target, x, edges, 'balanced')
    loss.backward(); norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True); opt.step(); sched.step()
    state = {'model': copy.deepcopy(m.state_dict()), 'optimizer': copy.deepcopy(opt.state_dict()), 'scheduler': sched.state_dict()}
    tmp = STUDY/'检查'/f'{args.device}_resume.pt'; save(tmp, state)
    def step(net, optimizer):
        optimizer.zero_grad(set_to_none=True)
        value, _ = loss_fn(net(x), y, target, x, edges, 'balanced')
        value.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True); optimizer.step()
    step(m, opt)
    expected = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    s = torch.load(tmp, map_location=args.device, weights_only=False)
    m.load_state_dict(s['model'], strict=True); opt.load_state_dict(s['optimizer']); sched.load_state_dict(s['scheduler'])
    step(m, opt)
    resume_error = max(float((v.cpu()-expected[k]).abs().max()) for k, v in m.state_dict().items())
    assert resume_error == 0, resume_error
    synthetic = torch.ones((2, 30, 55, 3), device=args.device); zeros = torch.zeros_like(synthetic)
    synthetic[:, 8:] *= 3
    _, b = loss_fn(synthetic, zeros, zeros, zeros, edges, 'balanced')
    _, u = loss_fn(synthetic, zeros, zeros, zeros, edges, 'control')
    assert abs(float(b['kd'])-2*math.sqrt(3)) < 1e-5
    assert abs(float(u['kd'])-((8+22*3)/30)*math.sqrt(3)) < 1e-5
    # Smoke-test archived dynamic metric implementation on two real train windows.
    from torch.utils.data import Subset
    dl = loader(Subset(ds, [0, 1]), 2)
    metrics = evaluate_all(m, dl, lambda net, past: net(past), torch.device(args.device), 1000., edges)
    assert len(metrics['mpjpe_per_frame_mm']) == 30 and all(math.isfinite(metrics[k]) for k in ('mpjpe_avg_mm', 'MPJVE_mm', '加速度误差_mm', '骨长误差_mm'))
    sync(args.device)
    report = {'passed': True, 'device': args.device, 'batch': args.batch, 'seconds': time.monotonic()-started,
              'resume_max_difference': resume_error, 'parameter_count': sum(p.numel() for p in m.parameters()),
              'loss': float(loss.detach()), 'gradient_norm': float(norm), 'paper_metrics_passed': True,
              'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20 if args.device == 'cuda' else None,
              'contract_sha256': digest(contract()), 'test_split_used': False}
    write(STUDY/'检查'/f'{args.device}_短测.json', report); print(json.dumps(report), flush=True)


def prepare(args):
    if not torch.cuda.is_available(): raise RuntimeError('Cache preparation requires CUDA')
    c = cfg(); seed_all(c['seed']); verify_sources()
    assert sha(args.data) == c['data_sha256']
    bound = contract(); fingerprint = digest(bound)
    cache = STUDY/'缓存'; cache.mkdir(exist_ok=True)
    if (cache/'完成.json').exists():
        verify_cache(); print('Teacher cache already verified', flush=True); return
    started = time.monotonic(); train = dataset(args.data, 'train'); val = dataset(args.data, 'val')
    for split, ds in [('train', train), ('val', val)]:
        write(cache/f'{split}_窗口.json', windows(ds))
    t = teacher('cuda'); temp = cache/'train_teacher.tmp.npy'
    arr = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float32, shape=(len(train),30,55,3))
    offset = 0
    with torch.no_grad():
        for i, batch in enumerate(loader(train,c['cache_batch_size'],workers=c['workers']),1):
            pred=t(batch['past'].cuda(non_blocking=True)); assert torch.isfinite(pred).all()
            v=pred.cpu().numpy(); arr[offset:offset+len(v)]=v; offset+=len(v)
            if i == 1 or i % 50 == 0: print(json.dumps({'phase':'teacher_cache','batch':i,'samples':offset,'seconds':time.monotonic()-started}),flush=True)
    assert offset == len(train); arr.flush(); del arr; temp.replace(cache/'train_teacher.npy')
    # Validate cache round-trip against online teacher using several distant windows.
    arr=np.load(cache/'train_teacher.npy',mmap_mode='r'); selected=[0, len(train)//2, len(train)-1]
    x=torch.stack([train[i]['past'] for i in selected]).cuda()
    with torch.no_grad(): online=t(x).cpu().numpy()
    max_diff=float(np.abs(online-arr[selected]).max()); assert max_diff < 2e-5, max_diff
    del arr,t; torch.cuda.empty_cache()
    frame_sum=np.zeros(30,dtype=np.float64); count=0
    for batch in loader(val,c['eval_batch_size'],workers=c['eval_workers']):
        e=torch.linalg.vector_norm(batch['past'][:,-1:]-batch['future'],dim=-1).mean(dim=2).double().numpy()*1000
        frame_sum+=e.sum(axis=0); count+=len(e)
    reference=frame_sum/count; assert np.isfinite(reference).all() and (reference>0).all()
    write(cache/'S1零速度参考.json',{'split':'S1','windows':count,'per_frame_mm':reference.tolist(),'window_sha256':digest(windows(val))})
    base=student('cuda'); metrics=eval_model(base,val,args.data,'cuda')
    write(cache/'初始S1.json',metrics)
    write(cache/'运行绑定.json',{'sha256':fingerprint,'contract':bound})
    items=['train_teacher.npy','train_窗口.json','val_窗口.json','S1零速度参考.json','初始S1.json','运行绑定.json']
    write(cache/'完成.json',{'status':'complete','contract_sha256':fingerprint,'max_online_cache_difference_m':max_diff,
          'seconds':time.monotonic()-started,'files':{rel:sha(cache/rel) for rel in items}})
    print(json.dumps({'phase':'cache_complete','seconds':time.monotonic()-started,'initial_S1':metrics['mpjpe_avg_mm']}),flush=True)


def verify_cache():
    cache=STUDY/'缓存'; done=read(cache/'完成.json')
    assert done['contract_sha256']==digest(contract())
    for rel,h in done['files'].items(): assert sha(cache/rel)==h,rel
    return done


class CachedTargets(Dataset):
    def __init__(self, ds):
        self.ds=ds; self.targets=None
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        if self.targets is None: self.targets=np.load(STUDY/'缓存/train_teacher.npy',mmap_mode='r')
        row=self.ds[i]; row['teacher']=torch.from_numpy(self.targets[i].copy()); return row


def train(args):
    if not torch.cuda.is_available(): raise RuntimeError('Formal training requires CUDA')
    c=cfg(); seed_all(c['seed']); verify_sources(); verify_cache()
    assert sha(args.data)==c['data_sha256']
    fp=digest(contract()); out=folder(args.group); data=out/'数据'; models=out/'模型'
    if (data/'训练冻结.json').exists():
        frozen=read(data/'训练冻结.json'); assert frozen['contract_sha256']==fp and sha(models/'采用学生模型.pt')==frozen['checkpoint_sha256']
        print('Already frozen',flush=True); return
    m=student('cuda'); opt,sched=optimizer_for(m); gen=torch.Generator().manual_seed(c['seed']+1)
    history=[]; start=1; latest=models/'最后检查点.pt'
    if latest.exists():
        s=torch.load(latest,map_location='cpu',weights_only=False)
        assert s['contract_sha256']==fp and s['group']==args.group
        m.load_state_dict(s['model_state_dict'],strict=True); opt.load_state_dict(s['optimizer_state_dict']); sched.load_state_dict(s['scheduler_state_dict'])
        history=s['history']; start=s['epoch']+1; gen.set_state(s['loader_rng']); restore(s['rng'])
    train_ds=dataset(args.data,'train'); val=dataset(args.data,'val')
    assert digest(windows(train_ds))==digest(read(STUDY/'缓存/train_窗口.json'))
    dl=loader(CachedTargets(train_ds),c['batch_size'],True,c['workers'],gen)
    assert len(dl)==c['steps_per_epoch']
    edges=torch.as_tensor(read_dataset_metadata(args.data)['bone_edges'],device='cuda',dtype=torch.long)
    write(data/'运行环境.json',{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,
          'gpu':torch.cuda.get_device_name(),'pid':os.getpid(),'config':c,'contract_sha256':fp})
    for epoch in range(start,c['epochs']+1):
        tick=time.monotonic(); m.train(); total=torch.zeros((),device='cuda'); seen=0; torch.cuda.reset_peak_memory_stats()
        for bi,batch in enumerate(dl,1):
            x,y,target=(batch[k].cuda(non_blocking=True) for k in ('past','future','teacher'))
            opt.zero_grad(set_to_none=True); loss,terms=loss_fn(m(x),y,target,x,edges,args.group)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),c['clip_grad_norm'],error_if_nonfinite=True); opt.step()
            total+=loss.detach()*len(x); seen+=len(x)
            if bi==1 or bi%50==0: print(json.dumps({'phase':'train','group':args.group,'epoch':epoch,'batch':bi,'batches':len(dl),'loss':float(loss.detach()),'seconds':time.monotonic()-tick}),flush=True)
        sync('cuda'); train_seconds=time.monotonic()-tick; validation_start=time.monotonic()
        metrics=eval_model(m,val,args.data,'cuda'); sync('cuda')
        assert math.isfinite(metrics['mpjpe_avg_mm'])
        row={'epoch':epoch,'steps':len(dl),'seen':seen,'train_loss':float(total/seen),'validation':metrics,
             'train_seconds':train_seconds,'validation_seconds':time.monotonic()-validation_start,'lr':opt.param_groups[0]['lr'],
             'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}
        history.append(row); sched.step()
        state={'model_state_dict':m.state_dict(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':sched.state_dict(),
               'epoch':epoch,'history':history,'rng':rng(),'loader_rng':gen.get_state(),'config':c,'group':args.group,'contract_sha256':fp}
        save(latest,state); write(data/'训练指标.json',history)
        print(json.dumps({'phase':'epoch_complete','group':args.group,'epoch':epoch,'S1_mpjpe_mm':metrics['mpjpe_avg_mm'],
                          'train_seconds':train_seconds,'validation_seconds':row['validation_seconds']}),flush=True)
    assert len(history)==10 and sum(r['steps'] for r in history)==3450
    save(models/'采用学生模型.pt',{'model_state_dict':m.state_dict(),'epoch':10,'config':c,'group':args.group,'contract_sha256':fp})
    write(data/'训练冻结.json',{'status':'complete','epoch':10,'updates':3450,'selection':'fixed_epoch_10',
          'checkpoint_sha256':sha(models/'采用学生模型.pt'),'contract_sha256':fp,'test_split_loaded_during_training':False})
    write(data/'训练耗时.json',{'train_seconds':sum(r['train_seconds'] for r in history),
          'validation_seconds':sum(r['validation_seconds'] for r in history),'epochs':10,'updates':3450,
          'shared_gpu':True,'not_exclusive_speed_benchmark':True})


def finalize(args):
    c=cfg(); seed_all(c['seed']); verify_sources(); fp=digest(contract()); verify_cache()
    assert sha(args.data)==c['data_sha256']
    for group in ('balanced','control'):
        frozen=read(folder(group)/'数据/训练冻结.json')
        assert frozen['contract_sha256']==fp and frozen['updates']==3450
        assert sha(folder(group)/'模型/采用学生模型.pt')==frozen['checkpoint_sha256']
    ds=dataset(args.data,'test'); rows=windows(ds); wh=digest(rows); assert wh==c['test_window_sha256']
    write(STUDY/'S10测试窗口.json',rows)
    ref=np.array(read(STUDY/'缓存/S1零速度参考.json')['per_frame_mm'])
    results=[]
    for group in ('baseline','balanced','control'):
        out=folder(group); result_path=out/'数据/S10最终测试结果.json'
        cp=STUDY/'公共依赖/初始学生.pt' if group=='baseline' else out/'模型/采用学生模型.pt'
        if result_path.exists():
            result=read(result_path); assert result['checkpoint_sha256']==sha(cp) and result['contract_sha256']==fp
        else:
            m=student('cuda'); state=torch.load(cp,map_location='cpu',weights_only=False); m.load_state_dict(state['model_state_dict'],strict=True)
            tick=time.monotonic(); metrics=eval_model(m,ds,args.data,'cuda',out/'数据/S10逐样本逐帧误差.npz'); sync('cuda')
            if group=='baseline': assert abs(metrics['mpjpe_avg_mm']-65.01161959171296)<.005
            e=np.array(metrics['mpjpe_per_frame_mm'])
            result={'状态':'完成','模型':GROUPS[group],'数据集':'GRAB','测试样本数':len(ds),'指标':metrics,
                    'Q':float(np.mean(e/ref)),'first8_mm':float(e[:8].mean()),'last22_mm':float(e[8:].mean()),
                    'checkpoint_sha256':sha(cp),'test_window_sha256':wh,'contract_sha256':fp,'test_seconds':time.monotonic()-tick,
                    'protocol':'S2-S9训练/S1诊断/S10冻结后测试;30FPS;30->30;55j;全窗口样本加权;mm'}
            write(result_path,result); del m; torch.cuda.empty_cache()
        results.append(result)
        files=[result_path,out/'数据/S10逐样本逐帧误差.npz',cp]
        if group!='baseline': files += [out/'数据/训练冻结.json',out/'数据/训练指标.json',out/'数据/训练耗时.json',out/'模型/最后检查点.pt']
        write(out/'数据/验收通过.json',{'status':'complete','files':{p.relative_to(STUDY).as_posix():sha(p) for p in files}})
        print(json.dumps({'phase':'test_complete','group':group,'MPJPE':result['指标']['mpjpe_avg_mm'],'Q':result['Q']}),flush=True)
    write(STUDY/'GRAB平衡蒸馏最终结果.json',results)
    import csv
    with (STUDY/'GRAB平衡蒸馏最终结果.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['model','mpjpe_mm','Q','first8_mm','last22_mm','checkpoint_sha256'])
        for r in results: w.writerow([r['模型'],r['指标']['mpjpe_avg_mm'],r['Q'],r['first8_mm'],r['last22_mm'],r['checkpoint_sha256']])


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['smoke','prepare','train','finalize']); p.add_argument('--data',required=True)
    p.add_argument('--group',choices=['balanced','control']); p.add_argument('--device',default='cuda'); p.add_argument('--batch',type=int,default=4)
    a=p.parse_args(); globals()[a.mode](a)
