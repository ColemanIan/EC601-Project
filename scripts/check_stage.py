"""Run ONE training step of a stage and show which parts received a gradient and whose BatchNorm statistics moved
(plan task P6.3). Run it before every long job; it takes about a minute.

python scripts/check_stage.py --stage configs/stages/joint_indoor_1.yaml

It exits with an error when a frozen part received a gradient or moved its statistics, or when a trainable part
received no gradient.
"""
import argparse

from cage.losses.terms import weighted_total
from cage.train import engine, freeze, stepcheck
from cage.train.stages import load_stage, term_weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    stage = load_stage(args.stage)
    model = engine.build_model(stage).to(args.device)
    freeze.train_mode(model, stage)
    sources, _ = engine.build_loader(stage, limit=8, workers=0)
    one_of_each = {}                                           # one batch of each kind the stage uses
    for kind, batch in engine.batches(sources):
        one_of_each.setdefault(kind, engine.to_device(batch, args.device))
        if len(one_of_each) == len([k for k in ("scenes", "shapes") if stage["data"].get(k)]):
            break

    def loss():
        total = 0.0
        for kind, batch in one_of_each.items():
            terms = engine.loss_terms(model, kind, batch, stage)
            print(f"{kind} batch: " + ", ".join(f"{name}={float(value):.4g}" for name, value in terms.items()))
            total = total + weighted_total(terms, term_weights(stage))
        return total

    report = stepcheck.step_report(model, loss)
    print("\n" + stepcheck.format_report(report))
    found = stepcheck.problems(report)
    if found:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(found))
    print("consistent with the stage file")


if __name__ == "__main__":
    main()
