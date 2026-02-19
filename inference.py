import argparse
import json
import time
from pathlib import Path
import os
import evaluate
from data.sft_model_eval_dataset import Custom_Dataset
from model.sft_summarizer import SFTSummarizer
from model.gpt_summarizer import GPTSummarizer
from data.data_builder import DataBuilder 
import wandb
import datetime


def _load_openai_api_key():
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key

    # Fallback: read from your key file
    key_path = "/users/PAS2414/abhaumik1/.openai_key"
    with open(key_path, "r") as f:
        key = f.read().strip()

    # Optionally put it back into the environment so OpenAI() can see it
    os.environ["OPENAI_API_KEY"] = key
    return key


def create_timestamped_dir(base_dir: str, run_name: str = None):
    base = Path(base_dir)

    if run_name:
        base = base / run_name

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = base / timestamp

    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

def _get_best_checkpoint_path(train_args):
    global_meta_path = os.path.join(train_args["root_output_dir"], "best_overall_meta.json")
    global_best_ckpt_path=""
    if os.path.exists(global_meta_path):
        with open(global_meta_path, "r") as f:
            meta = json.load(f)
        global_best_ckpt_path = meta["best_checkpoint_in_run"]

    return global_best_ckpt_path


def compute_rouge(preds, refs, prefix=""):
    rouge = evaluate.load('rouge')
    scores = rouge.compute(predictions=preds, references=refs)
    if prefix:
        scores = {f"{prefix}_{k}" : v for k, v in scores.items()}
    
    return scores

def run_sft_summarization(eval_subset, train_cfg, eval_cfg):
    print("Running SFT summarization...")
    sft = SFTSummarizer(
        base_model_name=train_cfg["model_name"],
        lora_ckpt_dir=_get_best_checkpoint_path(train_cfg),
        max_new_tokens=eval_cfg.get("max_new_tokens", 256),
        gpu_id=train_cfg["gpu_id"]
        # device=eval_cfg.get("device", "cuda"),
    )

    articles = [ex["article"] for ex in eval_subset]
    sft_preds = sft.summarize_batch(articles)
    return sft_preds

def run_gpt_baseline_batch(eval_subset, eval_cfg):
    print("Running GPT baseline summarization via Batch API...")

    api_key=os.getenv("OPENAI_API_KEY")

    builder = DataBuilder(tokenizer=None)
    gpt_batch = GPTSummarizer(
        model_name=eval_cfg["gpt_model_name"],
        data_builder=builder,
        api_key=api_key,
        max_new_tokens=eval_cfg.get("gpt_max_new_tokens", 256),
        temperature=eval_cfg.get("gpt_temperature", 0.3)
    )

    rows = [
        {"id": ex["id"], "article": ex["article"]}
        for ex in eval_subset
    ]

    test_dir = Path(eval_cfg.get("test_dir", "sft_inference_outputs"))
    test_dir.mkdir(parents=True, exist_ok=True)

    input_jsonl = test_dir/"gpt_baseline_input.jsonl"
    output_jsonl = test_dir/"gpt_baseline_output.jsonl"

    # Build input JSONL
    gpt_batch.build_batch_file(rows, str(input_jsonl))
    print(f"Batch input written to: {input_jsonl}")

    # Submit batch
    batch_id = gpt_batch.submit_batch(str(input_jsonl))
    print(f"Submitted batch, id = {batch_id}")
    
    # Poll until completed
    poll_interval = eval_cfg.get("batch_poll_interval", 30)
    while True:
        status_obj = gpt_batch.batch_client.get_status(batch_id)
        print("DEBUG full batch object:", status_obj)
        print("DEBUG errors:", getattr(status_obj, "errors", None))
        print("DEBUG error_file_id:", getattr(status_obj, "error_file_id", None))

        status = status_obj.status
        print(f"Batch status: {status}")
        if status == "completed":
            break
        if status in ("failed", "cancelled"):
            raise RuntimeError(f"Batch {batch_id} ended with status {status}")
        time.sleep(poll_interval)

    # Download + parse
    summaries = gpt_batch.download_and_parse(
        batch_id=batch_id,
        output_jsonl_path=str(output_jsonl),
    )
    print(f"Batch output written to: {output_jsonl}")

    # Map back to example order
    gpt_preds = [summaries.get(ex["id"], "") for ex in eval_subset]
    return gpt_preds


def main(ARGS):

    with open(ARGS.config, 'r') as f: 
        cfg = json.load(f)

    key = _load_openai_api_key()
    print("DEBUG: Loaded OpenAI key in Python, length =", len(key))
    train_config = cfg['train']
    data_config = cfg['data']
    eval_config = cfg['eval']

    data_loader = Custom_Dataset(split=eval_config['split'], num_samples=eval_config['n_eval_samples'],
                                 seed = eval_config['seed'], args=data_config)
    

    eval_subset = data_loader.load_custom_dataset()

    refs = [example['highlights'] for example in eval_subset]

    if train_config["log_wandb"]:
        wandb.init(
            project=train_config['experiment_name'],
            name= eval_config['run_name']
        )
    
    metrics = {}
    # work_dir = Path(eval_config.get("work_dir", "sft_inference_outputs"))
    # work_dir.mkdir(parents=True, exist_ok=True)
    run_name = eval_config["run_name"]
    base_dir = eval_config["test_dir"]
    work_dir = create_timestamped_dir(base_dir, run_name)

    # # sft inference + rouge
    sft_preds = None
    if eval_config["run_sft"]:
        sft_preds = run_sft_summarization(eval_subset, train_config, eval_config)
        sft_rouge = compute_rouge(sft_preds, refs, prefix="sft")
        metrics.update(sft_rouge)
        print("SFT ROUGE:", sft_rouge)

    # gpt + rouge
    gpt_preds = None
    if eval_config["run_gpt_baseline"]:
        gpt_preds = run_gpt_baseline_batch(eval_subset, eval_config)
        gpt_rouge = compute_rouge(gpt_preds, refs, prefix="gpt")
        metrics.update(gpt_rouge)
        print("GPT baseline ROUGE:", gpt_rouge)

    # save predictions
    preds_path = work_dir / "inference_predictions.jsonl"
    print(f">>> Writing combined predictions to {preds_path}")
    with preds_path.open("w", encoding="utf-8") as f:
        for i, ex in enumerate(eval_subset):
            row = {
                "id": ex["id"],
                "article": ex["article"],
                "highlights": ex["highlights"],
            }
            if sft_preds is not None:
                row["sft_pred"] = sft_preds[i]
            if gpt_preds is not None:
                row["gpt_pred"] = gpt_preds[i]
            f.write(json.dumps(row) + "\n")

    print("Final metrics:", metrics)
    if args.logwandb:
        wandb.log(metrics)
        wandb.finish()

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to the configuration file")
    parser.add_argument('--logwandb', action='store_true', help='Enable logging to WandB')
    args = parser.parse_args()

    main(args)
