"""Card 195: one line per family from run logs.  python3 tools/card195/tab.py runs/195/v_*.log"""
import re
import sys
KEYS = ("success", "alive", "died_at", "creature_hits", "creature_hits_asleep", "sheltered", "rooms_closed", "rooms_left", "room_steps", "first_high", "never_high", "closed_after_high",
        "steps_high_to_closed", "closed_before_first_hit_after_high", "highs_before_60", "seeks", "deprivation_losses_in_room", "wait_steps", "sleeps_in_room", "sleeps_outside")
for f in sys.argv[1:]:
    t = open(f).read()
    if "Traceback" in t:
        print(f, t[-700:])
        continue
    for fam in re.findall(r"^family (\d+):", t, re.M):
        line = re.search(r"^family %s: (.*)$" % fam, t, re.M).group(1)
        d = re.search(r"'death_by': (\{[^}]*\})", line).group(1)
        v = {k: (re.search(r"'%s': ([\d.]+|None)" % k, line) or [None, "-"])[1] for k in KEYS}
        print(f.split("/")[-1][:-4].ljust(16), fam, " ".join(f"{k}={x}" for k, x in v.items()), d.replace("'", "").replace(" ", ""))
    m = re.search(r"System 1 ([\d.]+) ms a step \(worst ([\d.]+)\)", t)
    p = re.search(r"planning ([\d.]+) ms a decision \(worst ([\d.]+)\)", t)
    print("   ", "S1", m.groups() if m else None, "plan", p.groups() if p else None)
