"""Card 176: card 174's label-free fit, unchanged (tools/card174/fit174.py), saved to runs/176.
  fit176.py --K 12 --seed 3 --steps 4000 --amp 1 --out k12_s3h"""
import factors as FA
import fit174 as F4

F4.OUT = FA.ROOT / "runs/176"
if __name__ == "__main__":
    F4.OUT.mkdir(parents=True, exist_ok=True)
    F4.fit()
