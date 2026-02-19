"""
Author: Aniket Bhaumik
Date: 2025-11-20
"""

from typing import Optional, Any

class DataBuilder:
    def __init__(self, tokenizer : Optional[Any] = None):
        self.tokenizer = tokenizer
        # self.EOS_TOKEN = tokenizer.eos_token if tokenizer.eos_token is not None else "<|eot_id|>"
        if tokenizer is not None and getattr(tokenizer, "eos_token", None) is not None:
            self.EOS_TOKEN = tokenizer.eos_token
        else:
            self.EOS_TOKEN = "<|eot_id|>"
    
    def build_input_text(self, batch):
        """
        takes a batch of examples from the CNN/DailyMail dataset and builds the training 
        string for SFT training.

        inputs:
            example: a single example from the CNN/DailyMail dataset (as a dict)
            batch: list of examples
            batch['article']: list of full news articles
            batch['highlights']: list of the ground truth summaries

        outputs:
            input_texts: list of strings, each string is the input string for SFT training
        """

        # print("\n===== DEBUG: formatting_func input =====")
        # print("TYPE:", type(batch))
        # print("KEYS:", batch.keys())
        # print("ARTICLE:", batch["article"][0][:100], "...")
        # print("HIGHLIGHTS:", batch["highlights"][0][:100], "...")

        # print("ARTICLE:", batch["article"][1][:100], "...")
        # print("HIGHLIGHTS:", batch["highlights"][1][:100], "...")
        # print("========================================\n")

        # print("DEBUG:", batch)
        # raise SystemExit("Stopping after debug print")

        system_msg = (
            "You are a helpful assistant that summarizes news articles into concise summaries.\n\n"
        )

        input_texts = []

        for article, highlight in zip(batch['article'], batch['highlights']):

            user_msg = (
                "Summarize the following news article into a concise and factual summary within 3-4 sentence\n"
                f"Article: {article}\n"
            )

            prompt = (
                f"System: {system_msg}"
                f"User: {user_msg}\n"
                "Assistant:"
            )

            completion = " " + highlight.strip() 

            text = prompt + completion + self.EOS_TOKEN

            input_texts.append(text)

        return input_texts

    def build_inference_prompt_sft(self, batch) -> str:
        system_msg = (
            "You are a helpful assistant that summarizes news articles into concise summaries.\n\n"
        )

        prompts =[]

        for article in batch["article"]:
            user_msg = (
                    "Summarize the following news article into a concise and factual summary within 3-4 sentence\n"
                    f"Article: {article}\n"
                )
            
            prompt = (
                    f"System: {system_msg}"
                    f"User: {user_msg}\n"
                    "Assistant:"
                )
        
            prompts.append(prompt)
        
        return prompts
    
    def build_inference_prompt_gpt(self, article: str) -> str:
        system_msg = (
            "You summarize news articles concisely and factually."
        )

        user_msg = (
            "Summarize the following article in 3-4 sentences. \n"
            f"Article: {article}\n"
        )

        prompt = (
            f"System: {system_msg}"
            f"User: {user_msg}\n"
            # "Assistant:"
        )

        return prompt

        # return [
        #     {"role": "system",
        #     "content": "You summarize news articles concisely and factually."},
        #     {"role": "user",
        #     "content": f"Summarize the following news article in 3–4 sentences:\n\n{article}"}
        # ]

    
    def build_dpo_prompt():
        pass