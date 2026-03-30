"""Qwen 3.5 runner adapter."""

from __future__ import annotations

from typing import Any

import torch

from .base import BaseRunner


class Qwen35Runner(BaseRunner):
    media_mode = "video_clip_path"

    def __init__(self, config):
        super().__init__(config)
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(config.model_id, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            config.model_id,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            attn_implementation="sdpa",
        ).eval()
        self.device = next(self.model.parameters()).device

    def run(self, prompt_text: str, media: dict[str, Any]) -> str:
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a professional industrial safety monitoring analyst."}],
            },
            {
                "role": "user",
                "content": [
                    *([{"type": "image", "image": media["roi_image"]}] if media.get("roi_image") is not None else []),
                    {"type": "video", "path": str(media["clip_path"])},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            fps=3,
        )
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.generation.max_new_tokens,
                do_sample=self.config.generation.do_sample,
                use_cache=True,
            )

        trimmed_ids = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs["input_ids"], output_ids)
        ]
        return self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
