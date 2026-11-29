"""Card 177: card 169's planner, unchanged (tools/card169/plan.py), reading card 177's checkpoint; outputs to runs/177/live.
  plan177.py --practice_all 1                   150 self-made problems -> runs/177/live/own.json
  plan177.py --task <1..5> --n 50 --seed 0      a benchmark task       -> runs/177/live/plan_task<t>_s0.json"""
import os, resource, sys
import torch
import plan as P

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
CK = P.ROOT / "runs/177" / (os.environ.get("WNET", "wnet_k12_s5h_0") + ".pt")
P.OUT = P.ROOT / "runs/177/live"
_Agent, _exit = P.SceneBFSAgent, os._exit


class Agent(_Agent):
    def __init__(self, rng, ckpt_path=None, **kw):
        super().__init__(rng, ckpt_path=CK, **kw)


def bye(code):
    print(f"checkpoint {CK.name} | peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)
    _exit(code)


P.SceneBFSAgent, os._exit = Agent, bye
if __name__ == "__main__":
    P.main()
