import os
import random
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler


def resize_fish_image(img: Image.Image, target_size=(128, 384)) -> Image.Image:
    # target_size is (height, width); PIL Image.resize expects (width, height)
    return img.resize((target_size[1], target_size[0]), Image.LANCZOS)


class RandomSolarize:
    def __init__(self, threshold: int = 128, p: float = 0.2):
        self.threshold = threshold
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return ImageOps.solarize(img, self.threshold)
        return img


class BalancedBatchSampler(Sampler):
    def __init__(self, data_source, n_ids: int = 16, n_per_id: int = 2):
        self.label_to_indices = defaultdict(list)
        for idx, (_, label) in enumerate(data_source.image_list):
            self.label_to_indices[label].append(idx)
        self.labels = list(self.label_to_indices.keys())
        self.n_ids = n_ids
        self.n_per_id = n_per_id
        self.num_samples = len(data_source)

    def __iter__(self):
        steps = self.num_samples // (self.n_ids * self.n_per_id)
        for _ in range(steps):
            selected_labels = random.sample(self.labels, self.n_ids)
            batch = []
            for label in selected_labels:
                indices = self.label_to_indices[label]
                replace = len(indices) < self.n_per_id
                batch.extend(np.random.choice(indices, self.n_per_id, replace=replace))
            yield batch

    def __len__(self) -> int:
        return self.num_samples // (self.n_ids * self.n_per_id)


class FishReIDDataset(Dataset):
    def __init__(self, root_dir: str, transform=None, input_size=(128, 384)):
        self.root_dir = root_dir
        self.transform = transform
        self.input_size = input_size
        self.image_list = []

        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Directory not found: {root_dir}")

        fish_ids = sorted(
            [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        )
        self.id_map = {id_str: i for i, id_str in enumerate(fish_ids)}

        for id_str in fish_ids:
            id_path = os.path.join(root_dir, id_str)
            label = self.id_map[id_str]
            for img_name in sorted(os.listdir(id_path)):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.image_list.append((os.path.join(id_path, img_name), label))

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, index: int):
        img_path, label = self.image_list[index]
        try:
            img = Image.open(img_path).convert("RGB")
            img = resize_fish_image(img, self.input_size)
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception as exc:
            print(f"Error loading image {img_path}: {exc}")
            return torch.zeros(3, self.input_size[0], self.input_size[1]), label
