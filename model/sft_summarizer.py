from __future__ import annotations
from typing import List, Optional

import torch
from unsloth import FastLanguageModel
from peft import PeftModel

from data.data_builder import DataBuilder


class SFTSummarizer:
    def __init__(
        self,
        base_model_name: str,
        lora_ckpt_dir: str,
        max_new_tokens: int = 256,
        gpu_id: int=0,
    ):
        """
        Args:
            base_model_name: e.g., "unsloth/Meta-Llama-3.1-8B"
            lora_ckpt_dir: directory with your best saved LoRA weights
            max_new_tokens: tokens to generate
            gpu_id: 0 for single processor 
        """
        self.gpu_id = gpu_id

        print("Loading base model...")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model_name,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )

        print("Loading LoRA checkpoint:", lora_ckpt_dir)
        self.model = PeftModel.from_pretrained(
            self.model,
            lora_ckpt_dir,
        )

        print("Merging LoRA weights...")
        self.model = self.model.merge_and_unload()

        # self.model = self.model.to(gpu_id)
        # self.model.to(device)
        # self.device = device
        self.max_new_tokens = max_new_tokens

        # for inference prompt
        self.data_builder = DataBuilder(self.tokenizer)



    @torch.no_grad()
    def summarize_batch(self, articles: List[str]) -> List[str]:
        summaries: List[str] = []

        device = self.model.device

        batch = {"article": articles}
        prompts = self.data_builder.build_inference_prompt_sft(batch)  # expect List[str]

        for prompt in prompts:
            tokens = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}

            output = self.model.generate(
                **tokens,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False,
            )

            # Strip prompt using token lengths (safer than len(prompt))
            input_len = tokens["input_ids"].shape[1]
            gen_ids = output[0][input_len:]

            gen_text = self.tokenizer.decode(
                gen_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()

            summaries.append(gen_text)

        return summaries
