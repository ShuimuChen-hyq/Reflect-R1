from pathlib import Path


def get_rank_indices(dataset_length, rank, world_size):
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    return list(range(rank, dataset_length, world_size))


def prepare_rank_output_dir(save_path, rank):
    output_dir = Path(save_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if rank != 0:
        return

    for stale_file in output_dir.glob("rank*.jsonl"):
        stale_file.unlink()

    merged_file = Path(f"{save_path}.jsonl")
    if merged_file.exists():
        merged_file.unlink()
