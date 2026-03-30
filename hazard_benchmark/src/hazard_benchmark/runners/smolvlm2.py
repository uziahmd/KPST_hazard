"""SmolVLM2 runner adapter."""

from __future__ import annotations

from typing import Any

import torch

from .base import BaseRunner


class SmolVLM2Runner(BaseRunner):
    media_mode = "video_array"

    def __init__(self, config):
        super().__init__(config)
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(config.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            config.model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        ).eval()

        if hasattr(self.model, "device") and self.model.device is not None:
            self.device = self.model.device
        else:
            self.device = next(self.model.parameters()).device

    def run(self, prompt_text: str, media: dict[str, Any]) -> str:
        content = []
        if media.get("roi_image") is not None:
            content.append({"type": "image", "image": media["roi_image"]})
        content.extend(
            [
                {"type": "video", "video": media["video_array"]},
                {"type": "text", "text": prompt_text},
            ]
        )
        messages = [{"role": "user", "content": content}]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            do_sample_frames=False,
        )
        moved: dict[str, Any] = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                if value.is_floating_point():
                    moved[key] = value.to(device=self.device, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
                else:
                    moved[key] = value.to(device=self.device)
            else:
                moved[key] = value

        with torch.no_grad():
            generated_ids = self.model.generate(
                **moved,
                max_new_tokens=self.config.generation.max_new_tokens,
                do_sample=self.config.generation.do_sample,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )

        input_len = moved["input_ids"].shape[1]
        new_token_ids = generated_ids[:, input_len:]
        return self.processor.batch_decode(new_token_ids, skip_special_tokens=True)[0].strip()

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
