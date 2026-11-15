from pathlib import Path
import os
from typing import BinaryIO, IO
import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    model = _unwrap_model(model)
    checkpoint = {
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_class': model.__class__.__name__,
        'model_config': getattr(model, 'config', {}),
    }
    # checkpoint.update(kwargs)
    if isinstance(out, (str, os.PathLike)):
        if not isinstance(out, (str)):
            out = str(out)
        # 确保父目录存在
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # 使用临时文件进行原子写入
            temp_path = out_path.with_suffix('.tmp')
            torch.save(checkpoint, temp_path)
            # 原子重命名（POSIX系统上保证原子性）
            temp_path.rename(out_path)
            print(f"Checkpoint saved successfully to {out_path}")
        except Exception as e:
            # 清理临时文件
            if temp_path.exists():
                temp_path.unlink()
            raise RuntimeError(f"Failed to save checkpoint: {e}")
    else:
        try:
            torch.save(checkpoint, out)
            if hasattr(out, 'flush'):
                out.flush()
            print(f"Checkpoint saved to file object")
        except Exception as e:
            raise RuntimeError(f"Failed to save checkpoint to file object: {e}")


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    checkpoint = torch.load(src) #, map_location=device, **kwargs)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    # torch.compile wraps the original model and prefixes state_dict keys with _orig_mod.
    # vLLM expects the original key names, so always sync/save with the unwrapped module.
    return model._orig_mod if hasattr(model, "_orig_mod") else model

from datetime import datetime
import os
import time
def get_log_and_output_dir(output_dir, model_name):
    now = datetime.now()
    current_time = now.strftime("%m-%d-%H-%M-%S") + "-" + model_name

    if not os.path.exists(f"{output_dir}/{current_time}"):
        os.makedirs(f"{output_dir}/{current_time}")
    output_dir = f"{output_dir}/{current_time}"
    log = Log(f"{output_dir}/logs.txt")
    return log, output_dir

from datetime import datetime
import os
import time


class Log:
    """
    日志类：
    - 终端 + 文件同时输出
    - 每行带 [墙钟时间 + 训练相对耗时]
    - 文件格式干净（不再带 tuple 的 ()/' '/,）
    - 用 with open 自动关闭文件，避免句柄泄漏
    """

    def __init__(self, log_path, time_key=True):
        self.path = log_path
        if time_key:
            self.path = self.path.replace(
                ".", "{}.".format(time.strftime("_%Y%m%d%H%M%S", time.localtime(time.time())))
            )

        # 记录 Log 创建时刻，用于计算相对耗时
        self._t0 = time.time()

        # 初始化文件头（覆盖写）
        with open(self.path, "w") as f:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                file=f,
            )
            print("****************开始记录*********************", file=f)

        print("log path:", self.path)
        print("****************开始记录*********************")

    def _elapsed_str(self) -> str:
        """返回从 Log 创建到现在的相对耗时，如 '0m03s' / '1h23m45s'。"""
        elapsed = time.time() - self._t0
        h, rem = divmod(int(elapsed), 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            return f"{h}h{m:02d}m{s:02d}s"
        return f"{m}m{s:02d}s"

    def __call__(self, *content):
        # 把 *args 拼成干净一行，避免 tuple 的 ()/' '/,
        msg = " ".join(str(c) for c in content)

        # [HH:MM:SS +1h23m45s] xxx
        t1 = time.strftime("%H:%M:%S", time.localtime())
        line = f"[{t1} +{self._elapsed_str()}] {msg}"

        print(line)
        with open(self.path, "a+") as f:
            print(line, file=f)

    def clean(self):
        """清空日志文件（保留文件头）。"""
        with open(self.path, "w") as f:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                file=f,
            )
            print("****************开始记录*********************", file=f)


import numpy as np
import random
import os
def set_seed(seed):
     os.environ['PYTHONHASHSEED'] = str(seed)
     torch.manual_seed(seed)
     np.random.seed(seed)
     random.seed(seed)
     if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False