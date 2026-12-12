"""Part B1: compare three contrastive losses in SimCLR.

The losses are NT-Xent, DCL and margin triplet (losses.py). The encoder, the projector,
the augmentations, the batch size and the number of epochs are the same for all three.
Only the temperature (NT-Xent, DCL) or the margin (triplet) is tuned.

Steps:
  1. Tuning: every loss with each of its values, pretrain then k-NN. The winner of a
     loss is the trial with the best k-NN accuracy on the validation split.
  2. Batch size: the winner of each loss again, with batch size 64 instead of 256.
  3. Evaluation of each winner: linear probe on Tiny-ImageNet, then k-NN and a
     linear probe on CIFAR-100.

This is the proxy setting: every run trains for PROXY_EPOCHS only.
For each run this script writes a config file to configs/ and starts train.py with it.

Run it from the midterm folder:  python run_part_b.py
A step that already has its results is skipped, so the script can be stopped and started again.
"""
import json
import os
import subprocess
import sys

PROXY_EPOCHS = 30
SMALL_BATCH_SIZE = 64  # config.SIMCLR_BATCH_SIZE is 256

# loss -> (the config value that is tuned, the values to try)
# The first search started at 0.07 and at 0.1, and the smallest value won for every loss.
# So the smaller values were added, to see where the accuracy stops rising.
SEARCH = {
    "nt_xent": ("TEMPERATURE", [0.03, 0.05, 0.07, 0.1, 0.2, 0.5]),
    "dcl": ("TEMPERATURE", [0.03, 0.05, 0.07, 0.1, 0.2, 0.5]),
    "triplet": ("TRIPLET_MARGIN", [0.05, 0.1, 0.2, 0.4, 0.8]),
}


def trial_name(loss, value):
    return f"b1_{loss}_{SEARCH[loss][0].lower()}{value}"


def best_value(loss):
    """The tuned value of a loss with the best k-NN accuracy on the validation split."""
    def accuracy(value):
        return load_results(trial_name(loss, value))["knn tiny 1.0"]["knn_val_accuracy"]

    return max(SEARCH[loss][1], key=accuracy)


def load_results(name):
    path = f"results/{name}.json"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_config(name, values, comment="Part B1 run, written by run_part_b.py"):
    path = f"configs/{name}.py"
    with open(path, "w") as f:
        f.write(f"# {comment}\n")
        for key, value in values.items():
            f.write(f"{key} = {value!r}\n")
    return path


def train(name, modes, dataset="tiny"):
    """Start train.py for the modes of this run that have no results yet."""
    done = load_results(name)
    missing = [mode for mode in modes if f"{mode} {dataset} 1.0" not in done]
    if not missing:
        print(f"skip {name} {modes} on {dataset}, it has results already")
        return
    command = [sys.executable, "train.py", "--config", f"configs/{name}.py", "--dataset", dataset, "--mode"]
    subprocess.run(command + missing, check=True)


if __name__ == "__main__":
    os.makedirs("configs", exist_ok=True)

    for loss, (key, candidates) in SEARCH.items():
        # 1. Tuning
        for value in candidates:
            name = trial_name(loss, value)
            write_config(name, {"CONTRASTIVE_LOSS": loss, key: value, "NUM_EPOCHS": PROXY_EPOCHS})
            train(name, ["pretrain_simclr", "knn"])

        value = best_value(loss)
        best = trial_name(loss, value)
        print(f"\nBest {loss}: {key} = {value} ({best})\n")

        # 2. The same run with a smaller batch: fewer negatives for every anchor.
        # The value is in the name, so a new winner gets a new run.
        name = f"{best}_batch{SMALL_BATCH_SIZE}"
        write_config(
            name,
            {
                "CONTRASTIVE_LOSS": loss,
                key: value,
                "NUM_EPOCHS": PROXY_EPOCHS,
                "SIMCLR_BATCH_SIZE": SMALL_BATCH_SIZE,
            },
        )
        train(name, ["pretrain_simclr", "knn"])

        # 3. The rest of the protocol for the winner. Its encoder is already saved.
        train(best, ["linear_probe"])
        train(best, ["knn", "linear_probe"], dataset="cifar100")
