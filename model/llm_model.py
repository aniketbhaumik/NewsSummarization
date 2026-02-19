"""
Author: Aniket Bhaumik
Date: 2025-11-20
"""

from unsloth import FastLanguageModel
# from transformers import AutoModelForCausalLM, AutoTokenizer

class LLM:
    def __init__(self, 
                 model_name: str, 
                 max_seq_length: int = 2048, 
                 peft_model_params: dict| None = None               
        ):
        self.model_name = model_name
        self.max_seq_length  = max_seq_length
        self.peft_model_params = peft_model_params
        
        self._base_model = None
        self._tokenizer = None
        self._peft_model = None

    # if tokenizer.eos_token is None:
    #     tokenizer.eos_token = "<|eot_id|>"

    def _configure_tokenizer(self):
        """
        Ensure tokenizer has pad_token
        """
        if self._tokenizer is None:
            raise ValueError("Tokenizer is not loaded yet.")

        # If model doesn't define a pad_token, use eos_token as pad
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id


    def load_base_model(self):
        """
        loads the model and tokenizer for the given model name
        """
        if self._base_model is None or self._tokenizer is None:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name = self.model_name,
                max_seq_length = self.max_seq_length,
                dtype=None,
                load_in_4bit=True,
            )

            self._base_model = model
            self._tokenizer = tokenizer
            self._configure_tokenizer()

        return self._base_model, self._tokenizer

        

    def load_peft_model(self, params: dict = None):
        """
        loads the peft model for the given model name
        """

        if self._peft_model is not None and self._tokenizer is not None:
            return self._peft_model, self._tokenizer

        model, tokenizer = self.load_base_model()

        peft_model = FastLanguageModel.get_peft_model(
            model,
            r=self.peft_model_params['r'],
            lora_alpha=self.peft_model_params['lora_alpha'],
            target_modules=self.peft_model_params['target_modules'],
            lora_dropout=self.peft_model_params['lora_dropout'],
            use_gradient_checkpointing=self.peft_model_params['use_gradient_checkpointing'],
            bias="none",
            random_state=512,
            use_rslora=False,
            loftq_config=None,
        )

        self._peft_model = peft_model

        return self._peft_model, tokenizer


            

            