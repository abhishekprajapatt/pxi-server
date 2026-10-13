import unittest

from config import CONFIG, calc_total_params


class PXIModelConfigTests(unittest.TestCase):
    def test_pxi_architecture_targets_about_800_million_parameters(self) -> None:
        self.assertEqual(CONFIG["model_name"], "PXI-800M")
        self.assertEqual(CONFIG["total_params"], 800_207_360)
        self.assertEqual(calc_total_params(), CONFIG["total_params"])

    def test_attention_head_dimension_is_64(self) -> None:
        self.assertEqual(
            CONFIG["hidden_dim"] // CONFIG["num_heads"],
            64,
        )


if __name__ == "__main__":
    unittest.main()
