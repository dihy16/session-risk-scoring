import unittest
from collections import Counter

from session_risk.split import N_FOLDS, iter_account_folds


class AccountFoldTests(unittest.TestCase):
    def test_accounts_stay_together_and_each_row_is_validated_once(self):
        account_ids = [f"account-{account}" for account in range(2 * N_FOLDS) for _ in range(3)]
        labels = [0, 0, 1] * (2 * N_FOLDS)
        folds = list(iter_account_folds(labels, account_ids))
        self.assertEqual(len(folds), N_FOLDS)
        validation_counts = Counter()
        validation_accounts = set()
        for training, validation in folds:
            with self.subTest(validation=validation):
                self.assertTrue(set(training).isdisjoint(validation))
                self.assertEqual(set(training) | set(validation), set(range(len(labels))))
                training_accounts = {account_ids[index] for index in training}
                held_out_accounts = {account_ids[index] for index in validation}
                self.assertTrue(training_accounts.isdisjoint(held_out_accounts))
                self.assertTrue(validation_accounts.isdisjoint(held_out_accounts))
                self.assertEqual({labels[index] for index in training}, {0, 1})
                self.assertEqual({labels[index] for index in validation}, {0, 1})
                validation_accounts.update(held_out_accounts)
                validation_counts.update(validation)
        self.assertEqual(validation_counts, Counter(range(len(labels))))
        self.assertEqual(validation_accounts, set(account_ids))
        self.assertEqual(folds, list(iter_account_folds(labels, account_ids)))
