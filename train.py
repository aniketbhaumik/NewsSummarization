import argparse
import json
import os 
import wandb
from utils import set_global_seed
from datasets import load_dataset, load_from_disk
from model.llm_model import LLM
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
from data.data_builder import DataBuilder
from datetime import datetime
import shutil

class Trainer:

    def __init__(self, train_dataset, val_dataset, config, gpu_id, log_wandb=True):
        self.config = config
        self.gpu = gpu_id
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        # if torch.cuda.is_available():
        #     torch.cuda.set_device(gpu_id)

        self.llm = LLM(
            model_name = config['model_name'],
            max_seq_length = config['max_seq_length'],
            peft_model_params = config['peft_model_params']
        )

        self.sft_model, self.tokenizer = self.llm.load_peft_model()
        self.sft_model = self.sft_model.to(gpu_id)
        # self.sft_model = self.sft_model.to(self.device)

        self.input_data = DataBuilder(self.tokenizer)

        self.log_wandb = log_wandb
        if(self.log_wandb):
            wandb.login()
            wandb.init(
                project=self.config['experiment_name'],
                name=self.config['run_name']
            )

        self.trainer = self.build_trainer()

    
    def save_best_model(self):
        # for current run
        best_metric_current_run = self.trainer.state.best_metric
        best_checkpoint_current_run = self.trainer.state.best_model_checkpoint

        run_best_dir = os.path.join(
            self.config["root_output_dir"],
            self.config["run_name"],
            "best_model",
        )
        os.makedirs(run_best_dir, exist_ok=True)

        # save per-run best
        self.trainer.save_model(run_best_dir)
        self.tokenizer.save_pretrained(run_best_dir)
        print(f"Saved best model for this run to: {run_best_dir}")


        # ---- GLOBAL BEST ACROSS RUNS ----
        global_best_dir = os.path.join(self.config["root_output_dir"], "best_overall_model")
        global_meta_path = os.path.join(self.config["root_output_dir"], "best_overall_meta.json")

        # load previous global best metric, if any
        if os.path.exists(global_meta_path):
            with open(global_meta_path, "r") as f:
                meta = json.load(f)
            prev_best_metric = meta.get("best_metric", float("inf"))
            print(f"Previous best metric: {prev_best_metric}")
        else:
            prev_best_metric = float("inf")
            meta = None
            print("No previous global best found.")

        # we are using eval_loss -> lower is better
        if best_metric_current_run < prev_best_metric:
            print(f"[GLOBAL BEST] New global best! {best_metric_current_run} < {prev_best_metric}")

            # clean old global best dir (if exists) to avoid stale files
            if os.path.exists(global_best_dir):
                shutil.rmtree(global_best_dir)
            os.makedirs(global_best_dir, exist_ok=True)

            # save current best model as global best
            self.trainer.save_model(global_best_dir)
            self.tokenizer.save_pretrained(global_best_dir)

            # update meta info
            new_meta = {
                "best_metric": float(best_metric_current_run),
                "saved_from_run": self.config["run_name"],
                "best_checkpoint_in_run": best_checkpoint_current_run,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(global_meta_path, "w") as f:
                json.dump(new_meta, f, indent=2)

            print(f"[GLOBAL BEST] Updated global best model at: {global_best_dir}")
        else:
            print(
                f"[GLOBAL BEST] Not improved: current {best_metric_current_run} "
                f">= previous {prev_best_metric}. Global best unchanged."
            )



    def build_trainer(self):
        sft_config = SFTConfig(
            learning_rate=self.config['init_lr'],
            max_steps=self.config['max_steps'],
            logging_steps=self.config['logging_steps'],

            eval_strategy=self.config['eval_strategy'],
            eval_steps =self.config['eval_steps'],
            save_strategy=self.config['save_strategy'],
            save_steps=self.config['save_steps'],
            save_total_limit=self.config['save_total_limit'],
            save_only_model= True,
            save_safetensors=True,

            per_device_train_batch_size=self.config['per_device_train_batch_size'],
            per_device_eval_batch_size=self.config['per_device_eval_batch_size'],
            gradient_accumulation_steps=self.config['gradient_accumulation_steps'],
            warmup_steps=self.config['warmup_steps'],
            weight_decay=self.config['weight_decay'],
            lr_scheduler_type=self.config['lr_scheduler_type'],
            optim=self.config['optim'],
            seed=self.config['seed'],

            output_dir=os.path.join(self.config['root_output_dir'], 
                                    self.config['run_name']),
            report_to="wandb" if self.log_wandb else None,

            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )    

        trainer = SFTTrainer(
            model=self.sft_model,
            tokenizer=self.tokenizer,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            args=sft_config,
            formatting_func=self.input_data.build_input_text,
            max_seq_length=self.config['max_seq_length'],
            packing=False
        )

        trainer = train_on_responses_only(
            trainer,
            instruction_part="User:",
            response_part="Assistant:",
        )
        return trainer
    
    def train(self):
        resume_ckpt = self.config['resume_pt']

        if resume_ckpt:
            self.trainer.train(resume_from_checkpoint=self.config['resume_pt'])
        else:
            self.trainer.train()

        self.save_best_model()

        return self.trainer



def main(ARGS):

    # load config file
    with open(ARGS.config, 'r') as f: 
        config = json.load(f)

    train_config = config['train']
    data_config = config['data']

    # set seed for reproducibility
    set_global_seed(train_config['seed'])

    # Prepare dataset
    dataset_path = os.path.join(data_config["root"], data_config["ds"])

    print(f"Loading dataset from: {dataset_path}")
    
    # ds = load_from_disk(dataset_path)
    ds = load_dataset("cnn_dailymail", "3.0.0", cache_dir=dataset_path)

    # train dataset
    train_dataset = ds["train"]

    # validation dataset
    val_dataset = ds["validation"]
    


    # initialize trainer
    gpu_id = train_config.get("gpu_id", 0)

    trainer = Trainer(
        train_dataset = train_dataset,
        val_dataset = val_dataset,
        config = train_config,
        gpu_id = gpu_id,
        log_wandb = ARGS.logwandb
    )


    print(f"Starting training for {train_config['max_steps']} steps....")
    trainer.train()
    print("Training Completd !!")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to the configuration file")
    parser.add_argument('--logwandb', action='store_true', help='Enable logging to WandB')
    args = parser.parse_args()

    main(args)
