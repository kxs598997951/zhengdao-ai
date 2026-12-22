"""Optional CPU smoke. Uses a tiny random 9-channel UNet, never downloads weights."""
import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "diffusers", "peft")),
                     "需要 requirements-quality.txt")
class Training(unittest.TestCase):
    def test_masked_fit_and_reload(self):
        import torch
        from diffusers import DDPMScheduler, StableDiffusionXLInpaintPipeline, UNet2DConditionModel
        from zhengdao.train import fit
        torch.set_num_threads(2)
        torch.manual_seed(19)
        model = UNet2DConditionModel(
            sample_size=8, in_channels=9, out_channels=4, down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",), block_out_channels=(16,), norm_num_groups=4,
            layers_per_block=1, cross_attention_dim=16, attention_head_dim=4, addition_embed_type="text_time",
            addition_time_embed_dim=4, projection_class_embeddings_input_dim=32)
        original = UNet2DConditionModel.from_config(model.config)
        original.load_state_dict(model.state_dict())
        sample = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), torch.ones(1, 1, 8, 8),
                  torch.randn(1, 7, 16), torch.randn(1, 8), torch.tensor([[64, 64, 0, 0, 64, 64]]))
        sample[2][:, :, :, :3] = 0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"adapter"
            losses, evidence = fit(model, DDPMScheduler(), [sample], 2, torch.device("cpu"), torch.float32, path)
            self.assertEqual(len(losses), 2)
            self.assertTrue(evidence['changed'])
            self.assertTrue(evidence['serialized_weights']['exact_match'])
            cls = StableDiffusionXLInpaintPipeline
            state, alpha = cls.lora_state_dict(str(path), local_files_only=True, use_safetensors=True,
                                               weight_name="pytorch_lora_weights.safetensors")
            cls.load_lora_into_unet(state, alpha, original, adapter_name="learned")
            model.eval()
            original.eval()
            x = torch.randn(1, 9, 8, 8)
            def predict(net):
                with torch.no_grad():
                    return net(x, 10, encoder_hidden_states=sample[3], added_cond_kwargs={
                        "text_embeds": sample[4], "time_ids": sample[5].float()}).sample
            actual = predict(original)
            torch.testing.assert_close(actual, predict(model))
            original.disable_adapters()
            self.assertFalse(torch.equal(actual, predict(original)))
