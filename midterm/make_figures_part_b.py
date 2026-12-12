"""Make the Part B summary tables and figures from the saved results. Nothing is trained here.

Reads results/b1_*.json and results/b2_*.json, writes figures/b1_*.png, figures/b2_*.png,
results/part_b_summary.md (the tables) and results/part_b_results_summary.json
(the same numbers for code).

Run it from the midterm folder:  python make_figures_part_b.py
It can run while run_part_b.py or run_part_b2.py is still training. Runs with no results
yet are left out, and the script prints which ones are missing.
"""
import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
from augmentations import SimCLRAugment, TINY_MEAN, TINY_STD
from datamodule import load_tiny_imagenet
from run_part_b import SEARCH, SMALL_BATCH_SIZE, trial_name
from run_part_b2 import POOL, DEFAULT, recipe_name

# One color and one marker per loss, the same in every figure.
# The marker is a second cue, so the losses can be told apart without color.
LOSSES = {
    "nt_xent": ("NT-Xent", "#257de0", "o"),
    "dcl": ("DCL", "#f47230", "s"),
    "triplet": ("Triplet", "#00b894", "^"),
}
# The evaluation steps of a final model: label in the figures -> key in a row of describe()
STEPS = {
    "Tiny-ImageNet\nk-NN": "knn_test",
    "Tiny-ImageNet\nlinear probe": "linear_probe_test",
    "CIFAR-100\nk-NN": "cifar_knn_test",
    "CIFAR-100\nlinear probe": "cifar_linear_probe_test",
}
MISSING = []  # runs and steps that have no results yet


def load_results(name):
    path = f"results/{name}.json"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def percent(results, step, metric):
    """One accuracy of a run in percent, or None when that step did not run yet."""
    if step not in results:
        return None
    return 100 * results[step][metric]


def describe(name):
    """Everything one SimCLR run produced, as one flat row. None if the run has no k-NN result yet."""
    results = load_results(name)
    if "knn tiny 1.0" not in results:
        MISSING.append(name)
        return None
    run_config = results["config"]
    pretrain = results["pretrain_simclr tiny 1.0"]
    loss = run_config["CONTRASTIVE_LOSS"]
    row = {
        "run": name,
        "loss": loss,
        "tuned": "margin" if loss == "triplet" else "temperature",
        "value": run_config[SEARCH[loss][0]],
        "batch_size": run_config["SIMCLR_BATCH_SIZE"],
        "epochs": run_config["NUM_EPOCHS"],
        "augmentations": run_config["AUGMENTATIONS"],
        "knn_val": percent(results, "knn tiny 1.0", "knn_val_accuracy"),
        "knn_test": percent(results, "knn tiny 1.0", "knn_test_accuracy"),
        "linear_probe_test": percent(results, "linear_probe tiny 1.0", "test_accuracy"),
        "linear_probe_test_top5": percent(results, "linear_probe tiny 1.0", "test_top5_accuracy"),
        "cifar_knn_test": percent(results, "knn cifar100 1.0", "knn_test_accuracy"),
        "cifar_linear_probe_test": percent(results, "linear_probe cifar100 1.0", "test_accuracy"),
        "cifar_linear_probe_test_top5": percent(results, "linear_probe cifar100 1.0", "test_top5_accuracy"),
        "winner": False,
    }
    # z is the projector output, the part the loss sees.
    # h is the encoder output, the part that k-NN and the linear probe use.
    for part in ("z", "h"):
        for stat in ("alignment", "uniformity", "std"):
            row[f"{part}_{stat}"] = pretrain[f"val_{part}_{stat}"]
    return row


def check_protocol(row):
    """Note the evaluation steps of a final model that did not run yet."""
    for step in STEPS.values():
        if row[step] is None:
            MISSING.append(f"{row['run']} ({step})")


def collect_b1():
    """Read every Part B1 run. Returns the tuning trials, the winners and the small-batch runs."""
    trials = {}  # loss -> list of rows, in the order of the tuned value
    winners = {}  # loss -> the row with the best validation k-NN accuracy
    small_batch = {}  # loss -> the row of the batch size 64 run
    for loss, (_, candidates) in SEARCH.items():
        rows = [describe(trial_name(loss, value)) for value in candidates]
        trials[loss] = [row for row in rows if row is not None]

        # The winner is chosen on the validation split, as in run_part_b.py.
        # It is only final when all the values of this loss have results.
        if len(trials[loss]) == len(candidates):
            winners[loss] = max(trials[loss], key=lambda row: row["knn_val"])
            winners[loss]["winner"] = True
            check_protocol(winners[loss])

            row = describe(f"{winners[loss]['run']}_batch{SMALL_BATCH_SIZE}")
            if row is not None:
                small_batch[loss] = row
    return trials, winners, small_batch


def collect_b2():
    """Read every Part B2 run. Returns the proxy runs (recipe -> row) and the full runs (name -> row)."""
    proxy = {}
    for path in sorted(glob.glob("results/b2_*.json")):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.startswith("b2_full"):
            continue
        row = describe(name)
        if row is not None:
            proxy[tuple(row["augmentations"])] = row

    full = {}
    for name in ("b2_full_default", "b2_full_best"):
        if os.path.exists(f"results/{name}.json"):
            row = describe(name)
            if row is not None:
                check_protocol(row)
                full[name] = row
    return proxy, full


def cell(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def table(header, rows):
    """A markdown table. rows: list of (cells, bold)."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for cells, bold in rows:
        if bold:
            cells = [f"**{text}**" for text in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def final_cells(row):
    # the frozen-encoder protocol of one final model, on both datasets
    return [
        cell(row["knn_test"]),
        cell(row["linear_probe_test"]),
        cell(row["linear_probe_test_top5"]),
        cell(row["cifar_knn_test"]),
        cell(row["cifar_linear_probe_test"]),
        cell(row["cifar_linear_probe_test_top5"]),
    ]


FINAL_HEADER = [
    "k-NN test", "linear probe test", "linear probe top-5",
    "CIFAR-100 k-NN test", "CIFAR-100 linear probe test", "CIFAR-100 linear probe top-5",
]


def write_tables(trials, winners, small_batch, proxy, full):
    """All the summary tables as one markdown file."""
    b1_rows = []
    for loss in LOSSES:
        b1_rows += trials.get(loss, []) + ([small_batch[loss]] if loss in small_batch else [])

    def run_cells(row):
        return [LOSSES[row["loss"]][0], f"{row['tuned']} {row['value']}", str(row["batch_size"])]

    lines = [
        "# Part B1: contrastive losses in SimCLR",
        "",
        "All accuracies are in percent, top-1 unless the column says top-5.",
        "k-NN val picks the winner of each loss (bold). The linear probe and CIFAR-100 are measured for the winners only.",
        "",
    ]
    lines += table(
        ["loss", "tuned value", "batch", "k-NN val"] + FINAL_HEADER,
        [(run_cells(row) + [cell(row["knn_val"])] + final_cells(row), row["winner"]) for row in b1_rows],
    )
    lines += [
        "",
        "## Embeddings of the validation split",
        "",
        "z is the projector output (what the loss sees), h is the encoder output (what k-NN and the probe use).",
        "Alignment and uniformity: lower is better. std is about 1 when every dimension is used, 0 after a collapse.",
        "",
    ]
    stats = [f"{part}_{stat}" for part in ("z", "h") for stat in ("alignment", "uniformity", "std")]
    lines += table(
        ["loss", "tuned value", "batch"] + [stat.replace("_", " ") for stat in stats],
        [(run_cells(row) + [cell(row[stat], 3) for stat in stats], row["winner"]) for row in b1_rows],
    )

    if proxy:
        best = full["b2_full_best"]["augmentations"] if "b2_full_best" in full else None
        ranked = sorted(proxy.values(), key=lambda row: -row["knn_val"])
        lines += [
            "",
            "# Part B2: augmentation ablation",
            "",
            f"Proxy runs with NT-Xent, {ranked[0]['epochs']} epochs, best first. "
            "Bold is the recipe that went to the full setting.",
            "",
        ]
        lines += table(
            ["augmentations", "k-NN val", "k-NN test", "h alignment", "h uniformity", "h std"],
            [
                (
                    [" + ".join(row["augmentations"]), cell(row["knn_val"]), cell(row["knn_test"])]
                    + [cell(row[f"h_{stat}"], 3) for stat in ("alignment", "uniformity", "std")],
                    row["augmentations"] == best,
                )
                for row in ranked
            ],
        )
    if full:
        lines += ["", "## Full setting", ""]
        lines += table(
            ["run", "loss", "epochs", "augmentations"] + FINAL_HEADER,
            [
                (
                    [name, LOSSES[row["loss"]][0], str(row["epochs"]), " + ".join(row["augmentations"])]
                    + final_cells(row),
                    False,
                )
                for name, row in full.items()
            ],
        )
    if MISSING:
        lines += ["", "Not finished yet: " + ", ".join(MISSING)]

    text = "\n".join(lines) + "\n"
    with open("results/part_b_summary.md", "w") as f:
        f.write(text)
    print(text)


def plot_tuning(trials, winners):
    """Validation k-NN accuracy against the tuned value. Left: the temperature losses. Right: triplet."""
    panels = (("TEMPERATURE", "temperature"), ("TRIPLET_MARGIN", "margin (cosine similarity)"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (key, xlabel) in zip(axes, panels):
        for loss, (label, color, marker) in LOSSES.items():
            if SEARCH[loss][0] != key or not trials.get(loss):
                continue
            values = [row["value"] for row in trials[loss]]
            accuracy = [row["knn_val"] for row in trials[loss]]
            if loss in winners:
                # A ring around the value that was chosen. Its accuracy goes in the legend,
                # because two winners can sit on the same spot.
                best = winners[loss]
                ax.scatter(best["value"], best["knn_val"], s=260, facecolors="none", edgecolors="black")
                label = f"{label} (best {best['knn_val']:.1f}%)"
            ax.plot(values, accuracy, color=color, marker=marker, markersize=7, linewidth=2, label=label)
        # The values are spaced by a ratio (0.1, 0.2, 0.4, ...), so a log axis spreads them evenly.
        ax.set_xscale("log")
        candidates = SEARCH["triplet" if key == "TRIPLET_MARGIN" else "nt_xent"][1]
        ax.set_xticks(candidates, [str(value) for value in candidates])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.margins(x=0.1, y=0.2)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:  # an empty panel has nothing to list
            ax.legend(loc="lower center")
    axes[0].set_ylabel("validation k-NN accuracy (%)")
    fig.suptitle("B1: tuning each loss on Tiny-ImageNet (ring = the chosen value)")
    fig.savefig("figures/b1_tuning.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_bars(ax, groups, series):
    """Grouped bars with the value written on top of every bar.

    groups: the labels on the x-axis.
    series: list of (label, color, hatch, one value per group). A value of None is left out.
    """
    width = 0.8 / len(series)
    for i, (label, color, hatch, values) in enumerate(series):
        for group, value in enumerate(values):
            if value is None:
                continue
            x = group + (i - (len(series) - 1) / 2) * width
            ax.bar(
                x, value, width * 0.92, color=color, hatch=hatch, edgecolor="white",
                label=label if group == 0 else None,
            )
            ax.annotate(
                f"{value:.1f}", (x, value), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.margins(y=0.12)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def plot_winners(winners):
    """The winner of each loss on the whole protocol: k-NN and linear probe, on both datasets."""
    series = []
    for loss, (label, color, _) in LOSSES.items():
        if loss in winners:
            best = winners[loss]
            name = f"{label} ({best['tuned']} {best['value']})"
            series.append((name, color, None, [best[step] for step in STEPS.values()]))
    if not series:
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    plot_bars(ax, list(STEPS), series)
    ax.set_ylabel("test top-1 accuracy (%)")
    ax.set_title("B1: the best run of each loss, frozen encoder")
    ax.legend()
    fig.savefig("figures/b1_loss_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_batch_size(winners, small_batch):
    """The winner of each loss with a large and a small batch. A smaller batch has fewer negatives."""
    losses = [loss for loss in LOSSES if loss in winners and loss in small_batch]
    if not losses:
        return
    large = winners[losses[0]]["batch_size"]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    # Every loss keeps its color. The hatched bar is the small batch.
    for group, loss in enumerate(losses):
        label, color, _ = LOSSES[loss]
        for offset, row, hatch in ((-0.2, winners[loss], None), (0.2, small_batch[loss], "///")):
            ax.bar(group + offset, row["knn_val"], 0.37, color=color, hatch=hatch, edgecolor="white")
            ax.annotate(
                f"{row['knn_val']:.1f}", (group + offset, row["knn_val"]),
                textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9,
            )
    ax.bar(0, 0, color="gray", edgecolor="white", label=f"batch size {large}")
    ax.bar(0, 0, color="gray", edgecolor="white", hatch="///", label=f"batch size {SMALL_BATCH_SIZE}")
    ax.set_xticks(range(len(losses)))
    ax.set_xticklabels([LOSSES[loss][0] for loss in losses])
    ax.set_ylabel("validation k-NN accuracy (%)")
    ax.set_title("B1: fewer negatives, the same loss settings")
    ax.margins(y=0.12)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()
    fig.savefig("figures/b1_batch_size.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_alignment_uniformity(trials):
    """Alignment against uniformity of h for every tuning trial (Wang & Isola, 2020).

    Lower is better on both axes, so the best corner is the bottom left.
    The number next to a point is its tuned value (temperature or margin).
    """
    if not any(trials.values()):
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for loss, (label, color, marker) in LOSSES.items():
        rows = trials.get(loss, [])
        if not rows:
            continue
        ax.scatter(
            [row["h_alignment"] for row in rows], [row["h_uniformity"] for row in rows],
            color=color, marker=marker, s=70, edgecolors="white", label=label, zorder=3,
        )
        for row in rows:
            ax.annotate(
                str(row["value"]), (row["h_alignment"], row["h_uniformity"]),
                textcoords="offset points", xytext=(6, 4), fontsize=8,
            )
    ax.set_xlabel("alignment of h (lower = the two views are closer)")
    ax.set_ylabel("uniformity of h (lower = more spread out)")
    ax.set_title("B1: alignment and uniformity of h, validation split")
    ax.margins(0.1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig("figures/b1_alignment_uniformity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(proxy):
    """B2: validation k-NN accuracy of every single augmentation and every pair, as in SimCLR Fig. 5.

    The diagonal is one augmentation alone. Our augmentations run in a fixed order,
    so (crop, color) and (color, crop) are the same run and the matrix is symmetric.
    """
    n = len(POOL)
    grid = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            recipe = tuple(name for name in POOL if name in (POOL[i], POOL[j]))
            if recipe in proxy:
                grid[i, j] = proxy[recipe]["knn_val"]
    if np.isnan(grid).all():
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(grid, cmap="Blues")
    middle = (np.nanmin(grid) + np.nanmax(grid)) / 2
    for i in range(n):
        for j in range(n):
            if not np.isnan(grid[i, j]):
                # white text on the dark cells, black on the light ones
                color = "white" if grid[i, j] > middle else "black"
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", color=color)
    ax.set_xticks(range(n), POOL)
    ax.set_yticks(range(n), POOL)
    ax.set_xlabel("second augmentation")
    ax.set_ylabel("first augmentation")
    fig.colorbar(image, label="validation k-NN accuracy (%)")
    title = "B2: one augmentation (diagonal) and every pair"
    if DEFAULT in proxy:
        title += f"\nall five together: {proxy[DEFAULT]['knn_val']:.1f}%"
    ax.set_title(title)
    fig.savefig("figures/b2_augmentation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_full(full):
    """B2: the best recipe against the SimCLR default, both trained in the full setting."""
    labels = {"b2_full_default": ("SimCLR default", "#9c9c9c"), "b2_full_best": ("best recipe", "#257de0")}
    series = []
    for name, row in full.items():
        label, color = labels[name]
        label = f"{label}: {' + '.join(row['augmentations'])}"
        series.append((label, color, None, [row[step] for step in STEPS.values()]))
    if not series:
        return
    row = next(iter(full.values()))

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    plot_bars(ax, list(STEPS), series)
    ax.set_ylabel("test top-1 accuracy (%)")
    ax.set_title(f"B2: full setting ({LOSSES[row['loss']][0]}, {row['epochs']} epochs), frozen encoder")
    ax.legend(loc="upper left")
    ax.margins(y=0.3)  # room for the legend above the bars
    fig.savefig("figures/b2_full_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation_examples(full):
    """B2: what a view looks like under each recipe.

    Every row is one recipe, and every column is a new random draw. Columns 1-4 are views
    of one image, columns 5-8 of another. Flip, color, gray and blur are applied with a
    probability, as in training, so some views in those rows are unchanged.
    """
    (images, _), _ = load_tiny_imagenet(config.DATA_DIR)
    originals = images[[0, 500]].repeat_interleave(4, dim=0)  # uint8 [8, 3, 64, 64]: 4 copies of 2 images

    recipes = {name: (name,) for name in POOL}
    recipes["all five\n(default)"] = DEFAULT
    if "b2_full_best" in full:
        recipes["best recipe"] = tuple(full["b2_full_best"]["augmentations"])

    mean = torch.tensor(TINY_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(TINY_STD).view(1, 3, 1, 1)
    rows = {"original": originals.float() / 255}
    torch.manual_seed(1)  # the same views every time the figure is made
    for label, recipe in recipes.items():
        views = SimCLRAugment(recipe, TINY_MEAN, TINY_STD)(originals)
        rows[label] = (views * std + mean).clamp(0, 1)  # undo the normalization, back to 0..1

    fig, axes = plt.subplots(len(rows), 8, figsize=(10, 1.3 * len(rows)))
    for row_axes, (label, views) in zip(axes, rows.items()):
        for ax, view in zip(row_axes, views):
            ax.imshow(view.permute(1, 2, 0))  # [3, 64, 64] -> [64, 64, 3] for matplotlib
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(label, rotation=0, ha="right", va="center")
    fig.suptitle("B2: random views under each augmentation recipe", y=0.92)
    fig.savefig("figures/b2_augmentation_examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    trials, winners, small_batch = collect_b1()
    proxy, full = collect_b2()

    write_tables(trials, winners, small_batch, proxy, full)
    plot_tuning(trials, winners)
    plot_winners(winners)
    plot_batch_size(winners, small_batch)
    plot_alignment_uniformity(trials)
    plot_heatmap(proxy)
    plot_full(full)
    plot_augmentation_examples(full)

    summary = {
        "b1_tuning_trials": trials,
        "b1_winners": winners,
        "b1_small_batch": small_batch,
        "b2_proxy_runs": list(proxy.values()),
        "b2_full_runs": full,
        "missing": MISSING,
    }
    with open("results/part_b_results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote figures/b1_*.png, figures/b2_*.png, results/part_b_summary.md and results/part_b_results_summary.json")
