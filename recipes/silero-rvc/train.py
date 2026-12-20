"""Train the 9216-row W640 model, then replay/fine-tune with EMA."""

import argparse
import json

from paths import ROOT
from finish import export
from quality import fit_first
from series import fit_second


def main(smoke=False):
    run = ROOT.parent / f"{ROOT.name}-smoke" if smoke else ROOT
    split = json.loads((run / "split.json").read_text())
    expected = (128, 8) if smoke else (22016, 74)
    if (len(split["train"]), len(split["dev"])) != expected:
        raise ValueError(f"Expected train/dev sizes {expected}; got {len(split['train'])}/{len(split['dev'])}")
    first_steps, second_steps = (20, 20) if smoke else (24000, 36000)
    fit_first(run, split, first_steps, smoke=smoke)
    fit_second(run, split, second_steps, smoke=smoke)
    if not smoke:
        export(run)
    else:
        print("Smoke run complete; no final model was exported", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke", action="store_true", help="train reduced real data through both stages without export"
    )
    main(parser.parse_args().smoke)
