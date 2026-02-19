import os
import random
from datasets import load_dataset



class Custom_Dataset:
    """
    creating a dataset of random 200 samples from CNN/DM , split = test
    """

    def __init__(self, split='test', num_samples=2000, seed=3707, args=None):
        self.split = split
        self.num_samples = num_samples
        self.seed =seed
        self.args = args
    

    def load_custom_dataset(self):
        data_config = self.args
        dataset_path = os.path.join(data_config["root"], data_config["ds"])

        full_dataset = load_dataset("cnn_dailymail", "3.0.0", 
                                    cache_dir=dataset_path, 
                                    split=self.split)

        # Shuffle and Slice logic
        shuffled_dataset = full_dataset.shuffle(seed=self.seed)
        subset_dataset = shuffled_dataset.select(range(self.num_samples))

        return subset_dataset
