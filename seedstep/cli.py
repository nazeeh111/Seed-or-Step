"""Offline example and evidence reconstruction."""

import argparse
import random
from pathlib import Path

from .session import Design, audit, canonical, run


class Demonstration:
    """Synthetic unit test. Draw the endpoint only if it is purchased."""

    def __init__(self):
        self.generator = random.Random(315)

    def start(self, comparison, seed_index):
        self.x = int(self.generator.random() < (0.96 if comparison == 0 else 0.04))
        return self.x

    def finish(self):
        return float(self.generator.random() < (0.985 if self.x else 0.015))


def main():
    parser = argparse.ArgumentParser(prog="seedstep")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="create a synthetic two-comparison experiment")
    demo.add_argument("file", type=Path)
    replay = commands.add_parser("audit", help="recompute a decision from visible observations")
    replay.add_argument("file", type=Path)
    replay.add_argument("--until", type=int)
    replay.add_argument("--sha256")
    replay.add_argument(
        "--show", action="store_true", help="print every precommitment, observation and update"
    )
    args = parser.parse_args()
    if args.command == "demo":
        result = run(Design(budget=320, extra=3), Demonstration(), args.file)
    else:
        result = audit(
            args.file,
            args.until,
            args.sha256,
            (lambda row: print(canonical(row))) if args.show else None,
        )
    print(canonical(result))
