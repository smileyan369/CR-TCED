"""在正式任务前单独生成共享训练/验证缓存，不读取S5。"""
from __future__ import annotations
import argparse
import sys
import time
import traceback
import torch
from study_common import ROOT, now, read, write
from study_training import build_cache

def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(); p.add_argument('--data-root', required=True)
    p.add_argument('--config', default=str(ROOT / 'configs/balanced.json'))
    p.add_argument('--cache-root', default=str(ROOT / 'cache'))
    p.add_argument('--report')
    args = p.parse_args(); torch.set_num_threads(1)
    started = time.monotonic()
    cfg = read(args.config)
    result = {'status': 'running', 'test_subjects_loaded': [], 'at': now()}
    try:
        path = build_cache(cfg, args.data_root, args.cache_root)
        result.update(status='passed', cache=str(path), datasets=read(path / '完成.json')['datasets'],
                      normalization_check=read(path / '训练统计核对.json'))
    except BaseException:
        result.update(status='failed', error=traceback.format_exc()); raise
    finally:
        result['seconds'] = time.monotonic() - started
        if args.report: write(args.report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__': main()
