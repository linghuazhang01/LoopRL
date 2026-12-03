"""Adapter for the frozen resumable math suite; parameters live in eval_1p4b.sh."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    if len(sys.argv) not in (2, 4):
        raise SystemExit('Usage: eval_1p4b.sh RUN_ROOT [MODE RANK]')
    root = Path(sys.argv[1]).resolve()
    cfg = json.loads(os.environ['LOOPRL_EVAL_1P4B_CONFIG'])
    shell = Path(__file__).with_suffix('.sh')
    suite = root / 'eval_math_suite.py'
    assert hashlib.sha256(suite.read_bytes()).hexdigest() == '617694922ad4be85938cd17509a6f839e81d702d6d228dc4a495d88f2ab62dd0'
    for mode in cfg['modes']:
        protocol = json.loads((root / mode / 'protocol.json').read_text())
        for key, value in cfg.items():
            if key in protocol:
                assert protocol[key] == value, (mode, key, protocol[key], value)
        assert protocol['model_id'] == 'ByteDance/Ouro-1.4B-Thinking'
        assert protocol['questions'] == 1637 and protocol['responses'] == 13096
        assert hashlib.sha256((root / mode / 'data/questions.jsonl').read_bytes()).hexdigest() == protocol['questions_sha256']
    if len(sys.argv) == 2:
        lock = (root / 'sequence.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for mode in cfg['modes']:
            summary = root / mode / 'summary.json'
            if summary.exists():
                result = json.loads(summary.read_text())
                if result['status'] == 'complete' and result['responses_completed'] == 13096:
                    continue
            assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip(), 'GPU occupied; inspect before recovery'
            children, identities = [], []
            for rank in range(cfg['world_size']):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), LOOPRL_EVAL_PYTHON=sys.executable)
                with (root / mode / 'logs' / f'rank{rank}.log').open('a') as log:
                    p = subprocess.Popen(['bash', str(shell), str(root), mode, str(rank)], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children.append(p)
                identities.append(dict(mode=mode, rank=rank, pid=p.pid, startticks=Path(f'/proc/{p.pid}/stat').read_text().rsplit(')', 1)[1].split()[19], pid_namespace=os.readlink(f'/proc/{p.pid}/ns/pid')))
            with (root / 'process_history.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=time.time(), processes=identities)) + '\n')
            (root / 'current_processes.json').write_text(json.dumps(identities, indent=2))
            codes = [p.wait() for p in children]
            (root / mode / 'exit_codes.json').write_text(json.dumps(codes))
            if any(codes):
                raise SystemExit('Worker failure; inspect whole group before native journal recovery')
            subprocess.run([sys.executable, str(suite), 'summarize', '--root', str(root / mode)], check=True)
            result = json.loads(summary.read_text())
            assert result['status'] == 'complete' and result['responses_completed'] == 13096
        print('ALL_THREE_MODES_COMPLETE', flush=True)
        return
    mode, rank = sys.argv[2], int(sys.argv[3])
    assert mode in cfg['modes'] and 0 <= rank < cfg['world_size']
    from rltt_baseline.loop_cd import LoopCDConfig, engine_overrides, register
    import vllm
    guidance = None if mode == 'base' else LoopCDConfig(ref_loop=cfg['ref_loop'], omega=cfg['modes'][mode], adaptive=mode == 'adaptive10', space=cfg['space']).validate(cfg['loops'])
    if guidance:
        register()
    original = vllm.LLM

    def engine(**kwargs):
        kwargs['hf_overrides'] = engine_overrides(guidance, cfg['loops'])
        for key in ('enforce_eager', 'enable_chunked_prefill', 'enable_prefix_caching', 'async_scheduling'):
            kwargs[key] = cfg[key]
        llm = original(**kwargs)
        resolved = llm.llm_engine.vllm_config
        graph_mode = str(resolved.compilation_config.cudagraph_mode)
        assert not resolved.model_config.enforce_eager and 'NONE' not in graph_mode, graph_mode
        (root / mode / 'preflight' / f'cuda_graph_rank{rank}.json').write_text(json.dumps(dict(enforce_eager=False, cudagraph_mode=graph_mode, engine_kwargs=kwargs), indent=2))
        return llm

    vllm.LLM = engine
    spec = importlib.util.spec_from_file_location('frozen_math_suite', suite)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.K, module.MAX_TOKENS = cfg['k'], cfg['max_new_tokens']
    module.TEMPERATURE, module.TOP_P = cfg['temperature'], cfg['top_p']
    from argparse import Namespace
    module.worker(Namespace(root=root / mode, rank=rank, world_size=cfg['world_size']))


if __name__ == '__main__':
    main()
