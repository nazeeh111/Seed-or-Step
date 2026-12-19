"""Accept only the recorded numeric-input repair, or byte-identical code."""

import json

from .common import DATA


def accepted(name, recorded, current):
    if recorded == current:
        return True
    reviewed = json.loads((DATA / "numeric-replay.json").read_text())[name]
    return recorded == reviewed["acquired"] and current == reviewed["checked"]
