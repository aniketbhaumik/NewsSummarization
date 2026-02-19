from typing import List, Optional, Dict, Any, Iterable
# from openai import OpenAI
from data.data_builder import DataBuilder
from eval.batch_client import OpenAIBatchClient

class GPTSummarizer:
    """
    Baseline summarizer using OpenAI's Batch API.

    Workflow:
      1) build_batch_file(rows)      -> writes input JSONL for Batch API
      2) submit_batch(...)           -> returns batch_id
      3) download_and_parse(...)     -> returns id -> summary mapping

    `rows` should be an iterable of dicts, each at least:
        {"id": <str>, "article": <str>}
    """

    def __init__(
        self,
        model_name: str,
        data_builder: DataBuilder,
        api_key: Optional[str],
        max_new_tokens: int = 256,
        temperature: float = 0.3,
    ):
        self.model_name = model_name
        self.data_builder = data_builder
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        self.batch_client = OpenAIBatchClient(
            model=model_name,
            api_key=api_key,
        )

    
    def build_batch_file(
        self,
        rows: Iterable[Dict[str, Any]],
        jsonl_path: str,
    ) -> None:
        """
        Build a JSONL file that the Batch API can consume for summarization.

        rows:
            Each row must have: 'id', 'article'.
        jsonl_path:
            Where to write the batch input file.
        """

        def request_builder(row: Dict[str, Any]) -> Dict[str, Any]:
            article = row["article"]
            prompt = self.data_builder.build_inference_prompt_gpt(article)

            body = {
                "model": self.model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": self.max_new_tokens,
                "temperature": self.temperature,
            }
            return body

        self.batch_client.build_input_file(
            rows=rows,
            output_path=jsonl_path,
            request_builder=request_builder,
        )


    def submit_batch(self, jsonl_path: str) -> str:
        """
        Upload the JSONL file and create a batch job.

        Returns:
            batch_id (str)
        """
        batch_id = self.batch_client.submit_batch(
            input_file_path=jsonl_path,
            endpoint="/v1/chat/completions",
        )
        return batch_id
    
    def download_and_parse(
        self,
        batch_id: str,
        output_jsonl_path: str,
    ) -> Dict[str, str]:
        """
        Download the batch output JSONL, parse it, and map IDs -> summaries.

        Returns:
            summaries: dict[id_str] = summary_str
        """
        # Download to file
        self.batch_client.download_output(
            batch_id=batch_id,
            output_path=output_jsonl_path,
        )

        # Parse custom_id -> text
        custom_to_text = self.batch_client.parse_chat_completions(
            output_path=output_jsonl_path,
        )

        # custom_id format is "row_<id>"
        id_to_summary: Dict[str, str] = {}
        for custom_id, text in custom_to_text.items():
            # strip off "row_" prefix if present
            if custom_id.startswith("row_"):
                ex_id = custom_id[4:]
            else:
                ex_id = custom_id
            id_to_summary[ex_id] = text

        return id_to_summary
