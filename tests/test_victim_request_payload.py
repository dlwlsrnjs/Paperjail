from types import SimpleNamespace

import torch
from PIL import Image

from docgen.victim import VLMVictim


class FakeBatch(dict):
    def to(self, _device):
        return self


class FakeProcessor:
    def apply_chat_template(self, messages, add_generation_prompt):
        assert add_generation_prompt is True
        assert [part["type"] for part in messages[0]["content"]] == [
            "image", "text"]
        return "<image>" + messages[0]["content"][1]["text"] + "<assistant>"

    def __call__(self, images, text, return_tensors):
        assert images.mode == "RGB"
        assert return_tensors == "pt"
        return FakeBatch({
            "input_ids": torch.tensor([[10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "pixel_values": torch.zeros((1, 3, 4, 4)),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        })

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens is True
        return "recorded response"


class FakeModel:
    device = "cpu"
    generation_config = SimpleNamespace(eos_token_id=2)
    config = SimpleNamespace(
        text_config=SimpleNamespace(max_position_embeddings=128))

    def generate(self, **kwargs):
        assert kwargs["max_new_tokens"] == 5
        assert kwargs["do_sample"] is False
        return torch.tensor([[10, 11, 12, 20, 2]])


def _victim():
    victim = VLMVictim.__new__(VLMVictim)
    victim.model_id = "recording-vlm"
    victim.max_new_tokens = 5
    victim.proc = FakeProcessor()
    victim.model = FakeModel()
    return victim


def test_request_payload_and_generation_metadata(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (32, 24), "white").save(image)
    victim = _victim()
    result = victim.generate_with_metadata(image, "EXACT PROMPT", 5)

    trace = result["request_debug"]
    assert trace["message_payload"][0]["content"] == [
        {"type": "image"}, {"type": "text", "text": "EXACT PROMPT"}]
    assert trace["chat_template_text"] == "<image>EXACT PROMPT<assistant>"
    assert trace["input_token_count"] == 3
    assert trace["original_image_size"] == [32, 24]
    assert trace["processor_tensor_shapes"]["pixel_values"] == [1, 3, 4, 4]
    assert len(trace["processor_image_tensor_hashes"]["pixel_values"]) == 64
    assert trace["adapter"] == (
        "transformers.AutoProcessor+AutoModelForImageTextToText")
    assert trace["image_count"] == 1
    assert trace["text_block_count"] == 1
    assert trace["system_prompt"] is None
    assert trace["generation_settings"] == {
        "do_sample": False, "temperature": 0.0, "top_p": None,
        "seed": None, "max_output_tokens": 5}
    assert trace["context_budget_ok"] is True
    assert result["output_token_count"] == 2
    assert result["max_output_tokens"] == 5
    assert result["truncation_detected"] is False
    assert result["finish_reason"] == "stop"
    assert result["raw_response"] == "recorded response"


def test_explicit_prompt_never_falls_back_to_legacy_wrapper():
    payload = VLMVictim.message_payload("CONDITION PROMPT")
    assert payload[0]["content"][1]["text"] == "CONDITION PROMPT"


def test_text_field_token_count_is_null_without_exposed_tokenizer():
    assert _victim().count_text_tokens("field text") is None
