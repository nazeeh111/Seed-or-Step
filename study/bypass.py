"""A paired timing intervention for methods which can omit the early evaluation."""

import gzip
import json
import random

from .benchmark import checked, envelope, payload, setup, stream
from .common import RESULTS, WORK, atomic, seed
from .training import REG, Pair, timed
from .tune import lineup
from .worlds import census, dataset, recipe_for


def direct(data, index, recipe):
    return Pair(data, index, recipe).advance(REG["end"])


def resumed(data, index, recipe):
    pair = Pair(data, index, recipe)
    pair.advance(REG["screen"])
    return Pair.restore(data, recipe, pair.checkpoint()).advance(REG["end"])


def measure(key, origin):
    data = dataset(key[1])
    recipe = recipe_for(data.name)
    order = random.Random(seed("timing", key))
    rows = []
    for index, *obs in origin:
        timings = {}
        methods = [direct, resumed]
        order.shuffle(methods)
        for action in methods:
            result, cpu, wall = timed(action, data, index, recipe)
            if list(result) != obs[2:] or obs != census()[data.name]["pairs"][index]:
                raise ValueError("endpoint changed on direct execution")
            timings[action.__name__] = [cpu, wall]
        rows.append([index, int(methods[0] == direct), *timings["direct"], *timings["resumed"]])
    return {"key": key, "times": rows}


def main():
    setup("live")
    full = next(m for m in lineup() if m.name == "fixed")
    complete = []
    for r in stream("live", full):
        name = r["key"][1]
        dest = WORK / "checkpoints" / "bypass" / (name + ".json")
        if not dest.exists():
            rec = measure(r["key"], r["origin"])
            atomic(dest, payload(envelope(rec)))
        rec = checked(json.loads(dest.read_text()))
        if rec["key"] != r["key"] or [z[0] for z in rec["times"]] != [z[0] for z in r["origin"]]:
            raise ValueError("timing roster changed")
        complete.append(rec)
        print(name, len(rec["times"]), flush=True)
    dest = RESULTS / "raw" / "bypass.json.gz"
    if not dest.exists():
        atomic(dest, gzip.compress(payload(complete), mtime=0))
    else:
        print("Fresh timing records are in work/checkpoints/bypass. Published times retained.")


if __name__ == "__main__":
    main()
