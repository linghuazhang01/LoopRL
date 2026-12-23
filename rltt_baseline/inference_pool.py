"""每张卡一个常驻 engine 子进程；父进程逐个广播 job，按 rank 收齐小结果。"""
import multiprocessing as mp
import os
import sys
import time
import traceback
from multiprocessing.connection import wait


def _worker(rank, device, factory, options, conn):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    try:
        engine = factory(rank, options)
        conn.send(("ok", None))
        while True:
            try:
                job = conn.recv()
            except EOFError:  # 父进程已退出
                return
            if job is None:
                return
            conn.send(("ok", engine(job)))
    except BaseException:
        tb = traceback.format_exc()
        print(f"[InferencePool rank {rank}]\n{tb}", file=sys.stderr, flush=True)
        try:
            conn.send(("err", tb))
        except OSError:
            pass
        sys.exit(1)


class InferencePool:
    def __init__(self, devices, factory, options):
        if not devices:
            raise ValueError("devices must not be empty")
        self.devices = [str(d) for d in devices]
        self.factory, self.options = factory, options
        self.procs, self.conns = [], []
        self._open = False

    def __enter__(self):
        if self.procs:
            raise RuntimeError("InferencePool cannot be re-entered")
        ctx = mp.get_context("spawn")
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        self._open = True
        try:
            try:
                for rank, device in enumerate(self.devices):
                    parent, child = ctx.Pipe()
                    # 子进程反序列化 factory 时就可能 import torch，
                    # 所以启动前就要让它继承正确的环境变量。
                    os.environ["CUDA_VISIBLE_DEVICES"] = device
                    # 不能用 daemon=True：vLLM 需要再创建子进程。
                    p = ctx.Process(
                        target=_worker, name=f"infer-{rank}", daemon=False,
                        args=(rank, device, self.factory, self.options, child))
                    try:
                        p.start()
                    except BaseException:
                        parent.close()
                        raise
                    finally:
                        child.close()
                    self.procs.append(p)
                    self.conns.append(parent)
            finally:
                if old is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = old
            self._collect()  # 等待所有 engine 就绪
        except BaseException:
            self.close(force=True)
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(force=exc_type is not None)
        return False

    def run(self, job):
        if not self._open:
            raise RuntimeError("InferencePool is not open")
        if not isinstance(job, dict):
            raise TypeError("job must be a dict")
        try:
            for conn in self.conns:
                try:
                    conn.send(job)
                except OSError:
                    pass  # worker 已退出，由 _collect 报告
            return self._collect()
        except BaseException:
            self.close(force=True)
            raise

    def _collect(self):
        results = [None] * len(self.procs)
        pending = set(range(len(self.procs)))
        while pending:
            wait([self.conns[r] for r in pending] + [p.sentinel for p in self.procs])
            for r, p in enumerate(self.procs):
                dead = not p.is_alive()
                if r in pending and self.conns[r].poll():
                    try:
                        status, value = self.conns[r].recv()
                    except (EOFError, OSError):
                        self._fail(r)
                    if status == "err":
                        self._fail(r, value)
                    results[r] = value
                    pending.remove(r)
                elif dead:
                    self._fail(r)
        return results

    def _fail(self, rank, tb=None):
        self.close(force=True)
        detail = tb or f"exited unexpectedly, exitcode={self.procs[rank].exitcode}"
        raise RuntimeError(
            f"worker rank {rank} (device {self.devices[rank]}) failed:\n{detail}")

    def close(self, force=False, grace=30.0):
        if not self._open:
            return
        self._open = False
        try:
            if not force:
                for conn in self.conns:
                    try:
                        conn.send(None)
                    except OSError:
                        pass
                deadline = time.monotonic() + grace
                for p in self.procs:
                    p.join(timeout=max(0, deadline - time.monotonic()))
        finally:
            for p in self.procs:
                if p.is_alive():
                    p.kill()
            for p in self.procs:
                p.join(timeout=10)
            for conn in self.conns:
                conn.close()
