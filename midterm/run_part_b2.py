"""Part B2: which augmentations make the best SimCLR views?

The loss is NT-Xent with its tuned temperature from B1. Only the recipe of a view changes
(config.AUGMENTATIONS). Everything else is the same in every run.

Steps:
  1. Proxy runs: each augmentation alone, every pair, and the SimCLR default (all five).
     Each is pretrained, then scored by k-NN accuracy on the validation split.
  2. Grow the best recipe: add one more augmentation at a time, and keep going while
     the validation k-NN accuracy improves.
  3. Full setting: the best loss of B1 with the best recipe, and with the SimCLR default.
     Both go through k-NN and the linear probe, on Tiny-ImageNet and on CIFAR-100.

For each run this script writes a config file to configs/ and starts train.py with it.

Run it from the midterm folder, after run_part_b.py:  python run_part_b2.py
A step that already has its results is skipped, so the script can be stopped and started again.
"""
import itertools
import os

from run_part_b import PROXY_EPOCHS, SEARCH, best_value, load_results, train, trial_name, write_config

FULL_EPOCHS = 100
# The pool. Each one removes a different shortcut that would let the encoder match two views:
#   crop   the views show different parts of the object, at different scales
#   flip   left and right carry no meaning for these classes
#   color  two crops of one image share their color histogram. Jitter removes that shortcut.
#   gray   the same idea, pushed further: sometimes there is no color at all
#   blur   fine texture and sharpness can't be used to match the views
POOL = ("crop", "flip", "color", "gray", "blur")
DEFAULT = POOL  # the SimCLR recipe uses all five


def recipe_name(recipe):
    return "b2_" + "_".join(recipe)  # ("crop", "color") -> b2_crop_color


def knn_val(recipe):
    return load_results(recipe_name(recipe))["knn tiny 1.0"]["knn_val_accuracy"]


def run_proxy(recipe, temperature):
    """Pretrain with this recipe for PROXY_EPOCHS, then k-NN."""
    name = recipe_name(recipe)
    values = {
        "CONTRASTIVE_LOSS": "nt_xent",
        "TEMPERATURE": temperature,
        "NUM_EPOCHS": PROXY_EPOCHS,
        "AUGMENTATIONS": recipe,
    }
    write_config(name, values, comment="Part B2 proxy run, written by run_part_b2.py")
    train(name, ["pretrain_simclr", "knn"])


def best_loss():
    """The loss of B1 whose tuned run has the best validation k-NN accuracy."""
    def accuracy(loss):
        return load_results(trial_name(loss, best_value(loss)))["knn tiny 1.0"]["knn_val_accuracy"]

    return max(SEARCH, key=accuracy)


if __name__ == "__main__":
    os.makedirs("configs", exist_ok=True)
    temperature = best_value("nt_xent")

    # 1. Each augmentation alone, every pair, and the default
    singles = [(name,) for name in POOL]
    pairs = list(itertools.combinations(POOL, 2))  # keeps the order of POOL
    for recipe in singles + pairs + [DEFAULT]:
        run_proxy(recipe, temperature)

    # 2. Start from the best single or pair, and try to add what is still missing
    best = max(singles + pairs, key=knn_val)
    while len(best) < len(POOL):
        bigger = [tuple(name for name in POOL if name in best or name == extra) for extra in POOL if extra not in best]
        for recipe in bigger:
            run_proxy(recipe, temperature)
        candidate = max(bigger, key=knn_val)
        if knn_val(candidate) <= knn_val(best):
            break  # one more augmentation does not help
        best = candidate
    print(f"\nBest recipe: {best}, validation k-NN accuracy {100 * knn_val(best):.2f}%\n")

    # 3. The full setting, for the best recipe and for the default
    loss = best_loss()
    key = SEARCH[loss][0]
    full_runs = {"b2_full_default": DEFAULT}
    if best != DEFAULT:
        full_runs["b2_full_best"] = best
    for name, recipe in full_runs.items():
        values = {
            "CONTRASTIVE_LOSS": loss,
            key: best_value(loss),
            "NUM_EPOCHS": FULL_EPOCHS,
            "AUGMENTATIONS": recipe,
        }
        write_config(name, values, comment="Part B2 full run, written by run_part_b2.py")
        train(name, ["pretrain_simclr", "knn", "linear_probe"])
        train(name, ["knn", "linear_probe"], dataset="cifar100")
