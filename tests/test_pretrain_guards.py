"""The declared species label space includes held-out zero-support classes."""

import unittest
from plant_health.evaluation.metrics import species_metrics


class SpeciesLabels(unittest.TestCase):

    def test_missing_heldout_class_does_not_shrink_species_macro_label_space(self):
        metrics = species_metrics([0], [0], num_classes=3, logits=[[3.0, 1.0, 0.0]])
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)
        self.assertEqual([row["support"] for row in metrics["per_class"]], [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
