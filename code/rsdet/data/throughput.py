"""Fixed-size detection batches for the single-GPU training profile."""
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, get_worker_info


class EpochOrder(Sampler):
    """Keep shuffle and augmentation independent of worker creation on resume."""
    def __init__(self, dataset, seed):
        self.size = len(dataset)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return self.size

    def __iter__(self):
        key = self.seed + self.epoch
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(key))
        for index in order.tolist():
            yield key, index


class EpochImages(Dataset):
    """Epoch travels with each index, including through Windows spawn queues."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.last_key = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        key, index = item
        if self.last_key != key:
            worker = get_worker_info()
            if worker is not None:
                # Reset local streams even when the process survives an epoch.
                seed = key * worker.num_workers + worker.id
                random.seed(seed)
                np.random.seed(seed % (2**32))
                torch.default_generator.manual_seed(seed)
            # With zero workers the trainer already restores the main RNG.
            self.last_key = key
        return self.dataset[index]


def pack_train(batch):
    images, targets = zip(*batch)
    # Faster R-CNN and the auxiliary branches use only transformed boxes and labels.
    boxes = [t["boxes"] for t in targets]
    labels = [t["labels"] for t in targets]
    return torch.stack(images), (torch.cat(boxes), torch.cat(labels), list(map(len, boxes)))


def unpack_train(images, packed, device):
    boxes, labels, lengths = packed
    pixels = images.to(device, non_blocking=True)
    boxes = boxes.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    targets = [{"boxes": b, "labels": y}
               for b, y in zip(boxes.split(lengths), labels.split(lengths))]
    return list(pixels.float().div_(255.).unbind(0)), targets
