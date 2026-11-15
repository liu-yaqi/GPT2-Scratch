import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class ShardedBinDataset(Dataset):
    """
    读取数据 .bin 分片，供 PyTorch 训练使用。
    每个 shard 格式：256 x int32 header + uint16 token 序列。
    header[0] = 20240520 (magic), header[1] = 1 (version), header[2] = token 数, header[3] 保留。
    """

    def __init__(self, 
                 data_pattern, 
                 context_length=1024, 
                 process_rank=0, 
                 num_processes=1
                ):
        self.context_length = context_length
        self.process_rank = process_rank
        self.num_processes = num_processes

        # 找到所有匹配的分片文件，并按文件名排序
        self.shard_files = sorted(glob.glob(data_pattern))
        if not self.shard_files:
            raise FileNotFoundError(f"No shards found matching: {data_pattern}")

        # 读取每个分片的 header，获取 token 数量，并建立全局 token 偏移
        self.shard_ntokens = []
        self.shard_offsets = []  # 每个 shard 在全局 token 流中的起始位置
        total = 0
        for fname in self.shard_files:
            with open(fname, "rb") as f:
                header = np.fromfile(f, dtype=np.int32, count=256)
            assert header[0] == 20240520, f"magic number mismatch in {fname}"
            assert header[1] == 1, f"unsupported version in {fname}"
            ntok = int(header[2])
            # 可选：校验文件实际大小是否与 header 一致
            expected_bytes = 256 * 4 + ntok * 2
            actual_bytes = os.path.getsize(fname)
            assert actual_bytes == expected_bytes, (
                f"size mismatch in {fname}: header says {ntok} tokens "
                f"({expected_bytes} bytes), but file is {actual_bytes} bytes"
            )
            self.shard_ntokens.append(ntok)
            self.shard_offsets.append(total)
            total += ntok

        self.total_tokens = total
        if self.total_tokens <= self.context_length:
            raise ValueError(f"Dataset too small: {self.total_tokens} tokens for context_length={self.context_length}")

        # DDP 支持：每个进程只负责一部分全局 token 范围（可选，见下文说明）
        # 这里简单按 token 范围切分，每个 rank 拿到的样本数大致相同
        if self.num_processes > 1:
            tokens_per_proc = self.total_tokens // self.num_processes
            self.proc_start = process_rank * tokens_per_proc
            self.proc_end = self.proc_start + tokens_per_proc if process_rank < num_processes - 1 else self.total_tokens
        else:
            self.proc_start = 0
            self.proc_end = self.total_tokens

        # 该进程可用的“合法起点”数量：需要保证从起点往后能读到 context_length + 1 个 token
        self.valid_length = max(0, (self.proc_end - self.proc_start) - self.context_length - 1)

        # 延迟打开 memmap，避免文件句柄过多
        self._memmaps = {}

    def _get_memmap(self, shard_idx):
        """按需打开某个 shard 的 memmap，跳过 1024 字节 header。"""
        if shard_idx not in self._memmaps:
            path = self.shard_files[shard_idx]
            # mode='r' 只读；offset=1024 跳过 header；dtype=uint16
            self._memmaps[shard_idx] = np.memmap(
                path, dtype=np.uint16, mode="r",
                offset=256 * 4, shape=(self.shard_ntokens[shard_idx],)
            )
        return self._memmaps[shard_idx]

    def _global_token_at(self, global_idx):
        """返回全局 token 流中第 global_idx 个 token。"""
        # 二分查找 shard
        import bisect
        shard_idx = bisect.bisect_right(self.shard_offsets, global_idx) - 1
        local_idx = global_idx - self.shard_offsets[shard_idx]
        return self._get_memmap(shard_idx)[local_idx]

    def _read_range(self, global_start, length):
        """从全局 token 流中读取连续 length 个 token，可能跨 shard。"""
        tokens = []
        idx = global_start
        remaining = length
        while remaining > 0:
            import bisect
            shard_idx = bisect.bisect_right(self.shard_offsets, idx) - 1
            local_idx = idx - self.shard_offsets[shard_idx]
            shard_tokens = self._get_memmap(shard_idx)
            take = min(remaining, len(shard_tokens) - local_idx)
            tokens.append(shard_tokens[local_idx:local_idx + take])
            idx += take
            remaining -= take
        return np.concatenate(tokens) if len(tokens) > 1 else tokens[0]

    def __len__(self):
        return max(0, self.valid_length) // self.context_length ## !notice！

    def __getitem__(self, idx):
        global_start = self.proc_start + idx * self.context_length 
        buf = self._read_range(global_start, self.context_length + 1)
        
        # x = buf[:-1], y = buf[1:]
        x = torch.from_numpy(buf[:-1].astype(np.int64))
        y = torch.from_numpy(buf[1:].astype(np.int64))
        return x, y


if __name__ == "__main__":

    # 训练集：所有 train 分片；验证集：val 分片
    train_dataset = ShardedBinDataset(
        data_pattern="dev/data/edu_fineweb100B/edu_fineweb_train_*.bin",
        context_length=1024,
        process_rank=rank,
        num_processes=world_size,
    )
    val_dataset = ShardedBinDataset(
        data_pattern="dev/data/edu_fineweb100B/edu_fineweb_val_0.bin",
        context_length=1024,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=12,          # 与你之前的 batch_size 对应
        shuffle=True,           # 随机打乱样本顺序
        num_workers=4,          # 多进程预取
        pin_memory=True,        # 加速 CPU -> GPU 拷贝
        drop_last=True, # 丢弃最后一个不完整的 batch，保证所有 rank 每一步的 batch 形状一致
    )

    for x, y in train_loader:
        print(f"x.shape: {x.shape}, y.shape: {y.shape}")
        print(x,y)
        break