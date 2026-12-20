"""verl-free helpers of the Ouro engine (``verl09_engine``), testable on the CPU."""
import inspect
import os
import threading
from contextlib import contextmanager

# training losses that read only some loops' log-probs (verl09_losses.objective): the other loops
# are computed without grad (rltt_per_loop.per_loop_token_stats, grad_loops); PLC and the vendor
# RLTT loss differentiate through every loop
PER_LOOP_GRAD = {"grpo": "last", "opd": "last", "extrap": "none"}


def per_loop_grad_mode(settings, kl_loss_coef=0.0):
    """``grad_loops`` of ``per_loop_token_stats`` for a training forward (``verl09_engine``).

    Full-vocabulary OPD (``full`` / ``topk``) differentiates ``opd_kd`` rather than
    ``per_loop_log_probs``, so when neither ``opd.rl_coef`` nor ``actor.kl_loss_coef`` reads the
    sampled-token log-probs, every loop's token stats run under ``no_grad`` (``"none"``).
    """
    settings = settings or {}
    method = settings.get("method", "grpo")
    if method == "opd" and not float(kl_loss_coef or 0.0):
        opd_cfg = settings.get("opd") or {}
        if (opd_cfg.get("estimator") in ("full", "topk")
                and float(opd_cfg.get("rl_coef", 0.0) or 0.0) == 0.0):
            return "none"
    return PER_LOOP_GRAD.get(method)


@contextmanager
def opd_teacher_on_device(engine, offload: bool, device=None):
    """Move ``engine.looprl_opd_teacher_model`` to ``device`` for ``update_actor`` when it rests on
    CPU (``actor.fsdp_config.param_offload``), and back to CPU afterwards so vLLM rollout,
    ``compute_log_prob`` and checkpoint saving do not share GPU memory with the unsharded teacher."""
    import torch

    teacher = getattr(engine, "looprl_opd_teacher_model", None)
    if teacher is None or not offload:
        yield
        return
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    teacher.to(device)
    try:
        yield
    finally:
        teacher.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def model_accepts(module, name):
    """Whether the wrapped causal LM's ``forward`` takes keyword ``name`` (a model directory
    built by an older ``prepare_model`` may not)."""
    for sub in module.modules():
        if type(sub).__name__.endswith("ForCausalLM"):
            return name in inspect.signature(type(sub).forward).parameters
    return False


def require_model_keywords(module, kwargs, names):
    """Raise when ``kwargs`` carries one of ``names`` that the model's ``forward`` does not take.
    The forward ends in ``**kwargs``, so a model directory built by an older ``prepare_model``
    would swallow the keyword and silently run without it."""
    missing = [name for name in names if name in kwargs and not model_accepts(module, name)]
    if missing:
        raise ValueError(f"the model directory predates {missing}: its forward would ignore "
                         "them; rebuild LOOPRL_MODEL_DIR with rltt_baseline.prepare_model")


class BackgroundWrites:
    """At most one file write running in a background thread; ``wait`` joins it and re-raises
    its exception (a failed checkpoint export stops the run, as a synchronous one would)."""

    def __init__(self):
        self._thread, self._error = None, None

    def start(self, fn, *args, **kwargs):
        self.wait()

        def run():
            try:
                fn(*args, **kwargs)
            except BaseException as exc:
                self._error = exc

        self._thread = threading.Thread(target=run, name="looprl-checkpoint-write", daemon=False)
        self._thread.start()

    def wait(self):
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join()
        error, self._error = self._error, None
        if error is not None:
            raise RuntimeError("background checkpoint write failed") from error


# written into huggingface/ by the background export once the weights are on disk; a directory
# without it is an export that has not finished (or was cut off by a crash)
HF_EXPORT_COMPLETE = "LOOPRL_EXPORT_COMPLETE"


@contextmanager
def deferred_hf_export(writes):
    """Inside the block, a ``PreTrainedModel.save_pretrained(path, state_dict=...)`` call made
    by this thread (verl's checkpoint manager exporting ``huggingface/`` from the gathered full
    state dict on rank 0) runs in ``writes``' background thread instead. The gather, the empty
    model and the config / tokenizer files stay synchronous; the weights written are the same
    tensors. Resume reads only the sharded model / optimizer / extra files, never ``huggingface/``.
    The export writes ``HF_EXPORT_COMPLETE`` into the directory when it has finished.
    """
    from transformers import PreTrainedModel

    original = PreTrainedModel.save_pretrained
    owner = threading.get_ident()

    def save_pretrained(model, *args, **kwargs):
        if threading.get_ident() != owner or kwargs.get("state_dict") is None:
            return original(model, *args, **kwargs)
        directory = kwargs.get("save_directory", args[0] if args else None)
        marker = None if directory is None else os.path.join(os.fspath(directory),
                                                             HF_EXPORT_COMPLETE)
        if marker is not None and os.path.exists(marker):
            os.remove(marker)

        def export():
            original(model, *args, **kwargs)
            if marker is not None:
                with open(marker, "w") as fh:
                    fh.write("weights written\n")

        writes.start(export)
        return None

    PreTrainedModel.save_pretrained = save_pretrained
    try:
        yield
    finally:
        PreTrainedModel.save_pretrained = original
