import torch
from torch.utils.data import Dataset
from datasets import load_dataset

class DAEDataset(Dataset):
    def __init__(self, dataset_name="imdb", split="train", max_text_len=None):
        super().__init__()
        self.dataset = load_dataset(dataset_name, split=split)
        self.max_text_len = max_text_len
        print(f"Loaded {dataset_name} {split} split: {len(self.dataset)} samples")
        print(f"Sample data: {self.dataset[0]}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        raw_text = self.dataset[idx]["text"]
        
        if self.max_text_len is not None:
            text_tokens = raw_text.split()
            if len(text_tokens) > self.max_text_len:
                raw_text = " ".join(text_tokens[:self.max_text_len])
        
        src_text = raw_text
        tgt_text = raw_text
        
        return src_text, tgt_text

    def collate_fn(self, batch):
        src_texts = [item[0] for item in batch]
        tgt_texts = [item[1] for item in batch]
        return src_texts, tgt_texts