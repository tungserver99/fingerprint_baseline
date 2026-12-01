import unittest

import torch

from robust_fp.fsr_verification import missing_verification_modes, scw_repetition_mask, scw_token_counts, verification_key


class SCWFSRTests(unittest.TestCase):
    def test_repetition_mask_counts_repeated_bigram_only_once(self):
        ids = torch.tensor([1, 2, 3, 1, 2, 3])
        mask = scw_repetition_mask(ids, 1)
        self.assertEqual(mask.tolist(), [True, True, True, True, False, False])

    def test_scw_counts_flattened_cross_response_boundaries(self):
        ids = torch.tensor([1, 2, 3, 1, 2, 3])
        attention = torch.ones_like(ids)
        green = torch.zeros((4, 4), dtype=torch.bool)
        green[1, 2] = True
        green[2, 3] = True
        counts = scw_token_counts(ids, attention, green, k=1, gamma=0.25)
        self.assertEqual((counts["G"], counts["T"]), (2, 3))

    def test_method_selects_eligibility_only_when_config_restricts_positions(self):
        self.assertEqual(verification_key({"tie_restricted": True}), "elig_z")
        self.assertEqual(verification_key({"tie_restricted": False}), "all_z")

    def test_missing_kgw_generation_reports_both_scored_modes(self):
        modes = missing_verification_modes("kgw_d4", "kgw")
        self.assertEqual(modes, [("SCW_original", "SCW_KGW"),
                                 ("NearTie_compatible_all_tokens", "kgw")])


if __name__ == "__main__":
    unittest.main()
