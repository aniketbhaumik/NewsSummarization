from openai import OpenAI
import json
from typing import Iterable, Dict, Any, Optional, Callable
from data.data_builder import DataBuilder

class OpenAIBatchClient:
    """
    wrapper around around OpenAI batch api call

    you pass in a `request_builder(row)` that returns the
    JSON body for a single /v1/chat/completions request

    Typical row example for summarization baseline:
        {
            "id": "42c0...",
            "article": "...",
        }

    Typical row example for judge eval:
        {
            "id": "42c0...",
            "article": "...",
            "prediction": "...",
            "highlights": "...",   # optional
        }
    """

    def __init__(self, model: str, api_key: str | None = None):
        self. client = OpenAI(api_key=api_key)
        self.model = model

        self.prompt_builder = DataBuilder(tokenizer=None)

    def build_input_file(self,
                         rows: Iterable[Dict[str, Any]],
                         output_path,
                         request_builder: Callable[[Dict[str, Any]], Dict[str, Any]]
                        ) -> None:
        """
        eval_rows: iterable of dicts with at least:
          'id':          unique identifier for sample
          'article':     the news article
          'prediction':  model-generated summary

          optionally:
          'highlights':  gold summary (for reference-aware mode)

        Writes JSONL to output_path where each line is a batch job.
        """
        with open(output_path, "w") as f:
            for row in rows:
                body = request_builder(row)

                if "model" not in body:
                    body["model"] = self.mode
                
                custom_id = f"row_{row.get('id', '')}"
                
                job = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                }

                f.write(json.dumps(job) + "\n")


    def submit_batch(
        self,
        input_file_path: str,
        endpoint: str = "/v1/chat/completions",
    ) -> str:
        """
        Upload the JSONL file and create a batch job.

        Args:
            input_file_path: Path to the JSONL file created by build_input_file.
            endpoint: Usually "/v1/chat/completions".

        Returns:
            batch_id: The ID of the created batch job.
        """

        with open(input_file_path, "rb") as f:
            batch_file = self.client.files.create(
                file=f,
                purpose="batch",
            )

        batch_job = self.client.batches.create(
            input_file_id=batch_file.id,
            endpoint=endpoint,
            completion_window="24h"
        )

        return batch_job.id
    

    def get_status(self, batch_id: str) -> Any:
        """
        Retrieve the status of a batch job.

        Returns:
            A batch object with fields:
              - id
              - status: "validating" | "queued" | "running" | "completed" | "failed"
              - output_file_id (when completed)
              - error_file_id (if failed)
        """
        return self.client.batches.retrieve(batch_id)
    

    def download_output(
        self,
        batch_id: str,
        output_path: str,
    ) -> None:
        """
        Download the batch output JSONL and save it to `output_path`.

        You usually call this after status == "completed".
        """
        batch = self.client.batches.retrieve(batch_id)

        if not batch.output_file_id:
            raise RuntimeError("Batch has no output_file_id yet. Is it completed?")

        file_id = batch.output_file_id
        # Newer OpenAI clients expose .content(file_id)
        content = self.client.files.content(file_id).read()

        with open(output_path, "wb") as f:
            f.write(content)
    

    def parse_chat_completions(
        self,
        output_path: str,
    ) -> Dict[str, str]:
        """
        Parse a batch output JSONL file where each response is a chat completion.

        Returns:
            dict: custom_id -> generated text (full assistant message content)
        """
        results: Dict[str, str] = {}

        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)

                custom_id = data["custom_id"]
                body = data["response"]["body"]

                message = body["choices"][0]["message"]["content"]
                if isinstance(message, str):
                    text = message
                else:
                    # If content is a list of parts (e.g. when using tool calls),
                    # you might need to join; here we assume plain string content.
                    text = str(message)

                results[custom_id] = text.strip()

        return results
    

    def parse_numeric_scores(
        self,
        output_path: str,
    ) -> Dict[str, Optional[int]]:
        """
        Convenience helper when each batch response is expected to be
        a single integer score (e.g., 1–10 from a judge prompt).

        Returns:
            dict: custom_id -> score (int) or None if parsing fails
        """
        scores: Dict[str, Optional[int]] = {}

        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                custom_id = data["custom_id"]
                body = data["response"]["body"]
                content = body["choices"][0]["message"]["content"].strip()

                try:
                    score = int(content)
                except ValueError:
                    score = None

                scores[custom_id] = score

        return scores
