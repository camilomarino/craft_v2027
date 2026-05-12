from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from typing import Any

from training.phase6.config.load_config import ConfigNode, load_config
from training.phase6.datasets.adapters import build_ddi100_train_dataset

_WORKER_DATASET: Any | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prefill phase6 DDI dense target cache.")
    parser.add_argument("--yaml", default="ddi_synth_full", help="Phase6 config name.")
    parser.add_argument("--limit", type=int, default=-1, help="Maximum samples to prefill.")
    parser.add_argument("--log-every", type=int, default=100, help="Progress interval.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    return parser.parse_args()


def _build_dataset(config_name: str) -> Any:
    config = ConfigNode(load_config(config_name))
    dataset = build_ddi100_train_dataset(config).legacy_dataset
    if dataset.saved_gt_dir is None:
        raise ValueError("DDI cache prefill requires data.saved_gt_dir to be set.")
    return dataset


def _init_worker(config_name: str) -> None:
    global _WORKER_DATASET
    _WORKER_DATASET = _build_dataset(config_name)


def _prefill_index(index: int) -> tuple[int, str, str]:
    if _WORKER_DATASET is None:
        raise RuntimeError("DDI cache prefill worker was not initialized.")
    dataset = _WORKER_DATASET
    cache_path = dataset._cache_path(dataset.samples[index])
    existed = cache_path.exists()
    dataset.load_saved_gt_score(index)
    return index, "hit" if existed else "write", str(cache_path)


def _prefill_serial(dataset: Any, indices: list[int], log_every: int) -> None:
    start = time.time()
    total = len(indices)
    for current, index in enumerate(indices, start=1):
        cache_path = dataset._cache_path(dataset.samples[index])
        existed = cache_path.exists()
        dataset.load_saved_gt_score(index)
        _log_progress(
            current,
            total,
            start,
            "hit" if existed else "write",
            str(cache_path),
            log_every,
        )


def _prefill_parallel(config_name: str, indices: list[int], workers: int, log_every: int) -> None:
    start = time.time()
    total = len(indices)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(config_name,),
    ) as pool:
        futures = [pool.submit(_prefill_index, index) for index in indices]
        for current, future in enumerate(as_completed(futures), start=1):
            _index, state, cache_path = future.result()
            _log_progress(current, total, start, state, cache_path, log_every)


def _log_progress(
    current: int,
    total: int,
    start: float,
    state: str,
    cache_path: str,
    log_every: int,
) -> None:
    if current != 1 and current != total and current % max(log_every, 1) != 0:
        return
    elapsed = max(time.time() - start, 1e-6)
    rate = current / elapsed
    remaining = (total - current) / rate if rate > 0 else 0.0
    print(
        "ddi_cache_prefill "
        f"sample={current}/{total} "
        f"state={state} "
        f"rate={rate:.2f}/s "
        f"eta={remaining/60:.1f}m "
        f"path={cache_path}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    dataset = _build_dataset(args.yaml)

    total = len(dataset)
    if args.limit > 0:
        total = min(total, args.limit)
    indices = [
        dataset.idx[offset] if dataset.idx is not None else offset
        for offset in range(total)
    ]

    workers = max(int(args.workers), 1)
    if workers == 1:
        _prefill_serial(dataset, indices, args.log_every)
    else:
        _prefill_parallel(args.yaml, indices, workers, args.log_every)


if __name__ == "__main__":
    main()
