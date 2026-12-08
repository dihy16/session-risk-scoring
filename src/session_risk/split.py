"""Create reproducible account-grouped folds for local evaluation."""

import argparse
import csv
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

N_FOLDS = 5


def iter_account_folds(
    labels: Sequence[int], account_ids: Sequence[str]
) -> Iterator[tuple[list[int], list[int]]]:
    """Yield training and validation row indices, with whole accounts in each fold."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=False)
    # Stratification uses the labels and account groups, so X is a length placeholder.
    for fold, (train_indices, val_indices) in enumerate(
        splitter.split(labels, labels, groups=account_ids), start=1
    ):
        for name, indices in (("training", train_indices), ("validation", val_indices)):
            if {labels[index] for index in indices} != {0, 1}:
                raise ValueError(f"Fold {fold} {name} requires both classes.")
        yield train_indices.tolist(), val_indices.tolist()


def read_split_inputs(path: Path) -> tuple[list[str], list[str], list[int]]:
    session_ids, account_ids, labels = [], [], []
    seen_sessions = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        required = {"session_id", "account_id", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            session_id = (row["session_id"] or "").strip()
            account_id = (row["account_id"] or "").strip()
            label = (row["label"] or "").strip()
            if not session_id or not account_id or label not in {"0", "1"}:
                raise ValueError(f"CSV line {reader.line_num} requires both IDs and a binary label.")
            if session_id in seen_sessions:
                raise ValueError(f"Duplicate session_id on CSV line {reader.line_num}: {session_id}")

            seen_sessions.add(session_id)
            session_ids.append(session_id)
            account_ids.append(account_id)
            labels.append(int(label))
    return session_ids, account_ids, labels


def fold_counts(indices: list[int], labels: list[int], account_ids: list[str]) -> tuple[int, int, int, int]:
    accounts = {account_ids[index] for index in indices}
    positives = [index for index in indices if labels[index] == 1]
    positive_accounts = {account_ids[index] for index in positives}
    return len(indices), len(accounts), len(positives), len(positive_accounts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"),
                        help="Path to the labeled training CSV (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="Write session-to-fold assignments to a new CSV")
    args = parser.parse_args()

    try:
        session_ids, account_ids, labels = read_split_inputs(args.input)
        folds = list(iter_account_folds(labels, account_ids))

        if args.output:
            validation_folds = [0] * len(labels)
            for fold, (_, val_indices) in enumerate(folds, start=1):
                for index in val_indices:
                    validation_folds[index] = fold
            with args.output.open("x", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("session_id", "account_id", "validation_fold"))
                writer.writerows(zip(session_ids, account_ids, validation_folds))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("fold", "train_sessions", "train_accounts", "train_positives",
                     "train_positive_accounts", "val_sessions", "val_accounts", "val_positives",
                     "val_positive_accounts", "val_positive_rate"))
    for fold, (train_indices, val_indices) in enumerate(folds, start=1):
        train_counts = fold_counts(train_indices, labels, account_ids)
        val_counts = fold_counts(val_indices, labels, account_ids)
        val_rate = f"{val_counts[2] / val_counts[0]:.2%}"
        writer.writerow((fold, *train_counts, *val_counts, val_rate))


if __name__ == "__main__":
    main()
