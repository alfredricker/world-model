"""Card 176: card 175's pooled scoring, unchanged (tools/card175/score175.py), written to runs/176.
  score176.py [--set val|fresh] <name> ...     the fit is looked for in runs/176, then runs/174 and runs/173."""
import factors as FA
import score175 as S5

S5.OUT = FA.ROOT / "runs/176"


def find(name):
    for d in ("runs/176", "runs/174", "runs/173"):
        if (FA.ROOT / d / f"{name}.pt").exists():
            return FA.ROOT / d / f"{name}.pt"
    raise FileNotFoundError(name)


S5.find = find
if __name__ == "__main__":
    S5.main()
