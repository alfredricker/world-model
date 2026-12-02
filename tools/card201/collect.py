"""Card 201: gather the runs' numbers into the card's results.json and print the tables.

  python3 tools/card201/collect.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "201"
CARD = ROOT / "experiments" / "201-gated-events-and-memory-ablation"


def row(r):
    b = r["boundaries"]
    out = dict(iters=r.get("iters"), secs=r.get("secs"), gate_rate=b["rate"], mean_slot_rate=r.get("mean_slot_rate"),
               strict_precision=b["strict"]["precision"], strict_macro_f1=b["strict"]["macro_f1"],
               strict_macro_f1_groups3=b["strict"]["macro_f1_groups3"], lenient_macro_f1=b["lenient"]["macro_f1"],
               recall=b["strict"]["recall"], recall_other_body=b["recall_other_body"])
    if "probes" in r:
        out.update(probe_mean_auroc=r["probe_mean_auroc"], probes=r["probes"])
    if "memory" in r:
        out.update(memory=r["memory"], ms_per_step=r["ms_per_step"])
    return out


if __name__ == "__main__":
    res = dict(card="201", datacheck=json.load(open(RUNS / "datacheck_s0.json")), runs={})
    for f in sorted(RUNS.glob("*.json")):
        if not any(t in f.name for t in ("_dev10", "_dev11", "_gate")) or f.name.startswith(("diag", "state_")):
            continue                                    # runs before the last change to the code (dev1-dev9) are left out
        res["runs"][f.stem] = row(json.load(open(f)))
    res["gate_fires_on"] = {f.stem[5:]: json.load(open(f)) for f in sorted(RUNS.glob("diag_*_gate_s0.json"))}
    res["state_check"] = {f.stem[6:]: json.load(open(f)) for f in sorted(RUNS.glob("state_*.json"))}
    json.dump(res, open(CARD / "results.json", "w"), indent=1)
    print(f"{'run':28s} {'rate':>6s} {'slot':>6s} {'prec':>6s} {'F1(5)':>6s} {'F1(3)':>6s} {'len.':>6s} {'probe':>6s}  recall gain/sleep/vital0/hdrop/death")
    for k, r in res["runs"].items():
        rc = r["recall"]
        print(f"{k:28s} {r['gate_rate']:6.3f} {r['mean_slot_rate'] or 0:6.3f} {r['strict_precision']:6.3f} {r['strict_macro_f1']:6.3f}"
              f" {r['strict_macro_f1_groups3']:6.3f} {r['lenient_macro_f1']:6.3f} {r.get('probe_mean_auroc', float('nan')):6.3f}  "
              + "/".join(f"{rc[e]:.2f}" for e in ("gain", "sleep", "vital0", "hdrop", "death")))
    for k, r in res["runs"].items():
        if "memory" in r:
            m = r["memory"]
            print(f"{k:28s} table AUROC {m['table_auroc|all']['model']:.4f} (last seen {m['table_auroc|all']['last_seen']:.4f}),"
                  f" across dark {m['table_auroc|across_dark']['model']:.4f}; static 51-150 {m['static_accuracy|51-150']['model']:.3f}"
                  f" (last seen {m['static_accuracy|51-150']['last_seen']:.3f}); creature within 4: {m['creature_within_4']['model']:.3f}"
                  f" (last seen {m['creature_within_4']['last_seen']:.3f}, recency {m['creature_within_4']['recency']:.3f}); {r['ms_per_step']:.2f} ms")
