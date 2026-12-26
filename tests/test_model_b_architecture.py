import unittest

import torch

from src.models.model_b import _build_model


class ModelBArchitectureTests(unittest.TestCase):
    def test_resnet50_and_convnext_have_four_channel_stems_and_scalar_heads(self):
        for backbone in ("resnet50", "convnext_tiny"):
            with self.subTest(backbone=backbone):
                model, head = _build_model(backbone)
                if backbone == "resnet50":
                    first_convolution = model.conv1
                    output_head = model.fc
                else:
                    first_convolution = model.features[0][0]
                    output_head = model.classifier[-1]
                self.assertEqual(first_convolution.in_channels, 4)
                self.assertEqual(output_head.out_features, 1)
                torch.testing.assert_close(
                    first_convolution.weight[:, 3:4],
                    first_convolution.weight[:, :3].mean(dim=1, keepdim=True),
                )
                self.assertIs(head, output_head)
                del model, head


if __name__ == "__main__":
    unittest.main()
