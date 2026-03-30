"""Gemma3 runner adapter."""

from __future__ import annotations

from typing import Any

import torch

from .base import BaseRunner


class Gemma3Runner(BaseRunner):
    media_mode = "multi_image_frames"

    def __init__(self, config):
        super().__init__(config)
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(
            config.model_id,
            trust_remote_code=True,
            padding_side="left",
        )
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            config.model_id,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            attn_implementation="sdpa",
        ).eval()
        self.device = next(self.model.parameters()).device

    def run(self, prompt_text: str, media: dict[str, Any]) -> str:
        user_content = []
        if media.get("roi_image") is not None:
            user_content.append({"type": "image", "image": media["roi_image"]})
        for frame in media["frames"]:
            user_content.append({"type": "image", "image": frame})
        user_content.append({"type": "text", "text": prompt_text})

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a professional industrial safety monitoring analyst."}],
            },
            {"role": "user", "content": user_content},
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        prepared: dict[str, Any] = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                prepared[key] = value.to(self.device)
            else:
                prepared[key] = value

        input_len = prepared["input_ids"].shape[-1]
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **prepared,
                max_new_tokens=self.config.generation.max_new_tokens,
                do_sample=self.config.generation.do_sample,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        generated_tokens = generated_ids[0, input_len:]
        return self.processor.decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
