import unittest
from types import SimpleNamespace

import torch
from trocr_sroie import transcription_loss


class PerfectDecoder:
    def prepare_decoder_input_ids_from_labels(self, labels):
        self.labels = labels
        shifted = labels.new_full(labels.shape, 1)
        shifted[:, 0] = 2
        shifted[:, 1:] = labels[:, :-1]
        return shifted.masked_fill(shifted == -100, 1)

    def __call__(self, encoder_outputs, decoder_input_ids, use_cache):
        assert decoder_input_ids.tolist() == [[2, 0, 3, 4, 2]]
        logits = torch.full((*self.labels.shape, 5), -20.0)
        logits.scatter_(2, self.labels.clamp_min(0).unsqueeze(-1), 20)
        return SimpleNamespace(logits=logits)


class AlignmentTest(unittest.TestCase):
    def test_aligned_targets_and_padding(self):
        labels = torch.tensor([[0, 3, 4, 2, -100]])
        self.assertLess(transcription_loss(PerfectDecoder(), None, labels).item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
