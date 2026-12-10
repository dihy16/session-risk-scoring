"""Investigate sensor counts within account subgroups using held-out predictions."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from session_risk.analysis.evaluation import load_reference_analysis, subgroup_masks, summarize_predictions, write_csv
from session_risk.features import parse_sensor_payload
from session_risk.train import collect_fold_predictions


def run_analysis(input_path: Path, output: Path, *, local_dir: Path = Path("outputs/sensor_analysis")) -> dict:
    reference_data = load_reference_analysis(input_path)
    config = reference_data.config
    sessions, labels, accounts = reference_data.sessions, reference_data.labels, reference_data.accounts
    splits, folds, reference = reference_data.splits, reference_data.folds, reference_data.scores
    if not config.include_sensor_count:
        raise ValueError("This comparison requires a selected model that includes sensor_count.")
    without_count_config = replace(config, include_sensor_count=False)
    print("Evaluating the same five folds with sensor_count omitted", flush=True)
    alternative = collect_fold_predictions(sessions, labels, accounts,
                                           config=without_count_config, split_indices=splits)
    if not np.array_equal(folds, alternative.validation_folds):
        raise ValueError("Reference and ablation fold assignments differ.")
    masks = subgroup_masks(labels, accounts)
    counts = np.array([len(parse_sensor_payload(row["sensor_payload"])) for row in sessions])
    rate_rows = []
    for subgroup, mask in masks.items():
        for count in sorted(set(counts.tolist())):
            selected = mask & (counts == count)
            total, positive = int(selected.sum()), int(labels[selected].sum())
            rate_rows.append({"subgroup": subgroup, "sensor_count": count, "sessions": total,
                              "positives": positive, "positive_rate": positive / total if total else None})

    metric_rows = []
    for variant, scores in (("selected_model", reference), ("without_sensor_count", alternative.scores)):
        for subgroup, mask in masks.items():
            metric_rows.append({"configuration": variant, "subgroup": subgroup, "fold": "pooled",
                                **summarize_predictions(labels, scores, accounts, mask)})
            for fold in range(1, len(splits) + 1):
                metric_rows.append({"configuration": variant, "subgroup": subgroup, "fold": fold,
                                    **summarize_predictions(labels, scores, accounts, mask & (folds == fold))})
    summary = {"selected_configuration": asdict(config), "ablation_configuration": asdict(without_count_config),
               "input_sha256": reference_data.manifest["input_sha256"], "additional_cv_fits": len(splits),
               "sensor_count_rates": rate_rows, "metrics": metric_rows}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sensor_count_rates.csv", rate_rows)
    write_csv(output / "sensor_count_ablation.csv", metric_rows)
    (output / "sensor_analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local = local_dir
    local.mkdir(parents=True, exist_ok=True)
    with (local / "without_sensor_count_oof.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("session_id", "account_id", "label", "validation_fold", "risk_score"))
        writer.writerows(zip((row["session_id"] for row in sessions), accounts, labels, folds, alternative.scores))
    save_figures(summary, output)
    print(f"Saved sensor subgroup analysis to {output}")
    return summary


def save_figures(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    groups = ("all_accounts", "dominant_six", "remaining_accounts")
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout="constrained", sharex=True)
    for ax, group in zip(axes, groups):
        rows = [row for row in summary["sensor_count_rates"] if row["subgroup"] == group]
        x = [row["sensor_count"] for row in rows]
        y = [row["positive_rate"] if row["positive_rate"] is not None else np.nan for row in rows]
        ax.plot(x, y, marker="o", color="#316b9b")
        overall = sum(row["positives"] for row in rows) / sum(row["sessions"] for row in rows)
        ax.axhline(overall, linestyle="--", color="#a34528", label=f"Group prevalence {overall:.2%}")
        for row, rate in zip(rows, y):
            ax.annotate(f"{row['positives']}/{row['sessions']}", (row["sensor_count"], rate),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set(title=group.replace("_", " ").capitalize(), ylabel="Suspicious share",
               ylim=(0, min(1.08, max(y) * 1.35 + 0.001)))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].set(xlabel="Number of sensors reported", xticks=x)
    fig.suptitle("Sensor counts within account subgroups; labels show positives / sessions")
    fig.savefig(figures / "sensor_count_rates.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    for ax, group in zip(axes, groups):
        for name, color in (("selected_model", "#316b9b"), ("without_sensor_count", "#a34528")):
            rows = [row for row in summary["metrics"] if row["subgroup"] == group
                    and row["configuration"] == name and row["fold"] != "pooled"]
            ax.plot([row["fold"] for row in rows], [row["average_precision"] for row in rows],
                    marker="o", label=name.replace("_", " "), color=color)
        ax.set(title=group.replace("_", " "), xlabel="Validation fold", ylabel="Average precision", xticks=range(1, 6))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Added value of the explicit sensor-count feature")
    fig.savefig(figures / "sensor_count_ablation.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/subgroups"))
    parser.add_argument("--local-dir", type=Path, default=Path("outputs/sensor_analysis"))
    args = parser.parse_args()
    try:
        run_analysis(args.input, args.output, local_dir=args.local_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Sensor analysis failed: {error}\n")


if __name__ == "__main__":
    main()
