import csv
import os
import random
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'
}


def is_image_file(filename):
    return os.path.splitext(filename)[1].lower() in IMG_EXTENSIONS


def list_image_files(root_dir):
    image_files = []
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if is_image_file(fname):
                path = os.path.relpath(os.path.join(root, fname), root_dir)
                image_files.append(path)
    image_files.sort()
    return image_files


def read_csv_metadata(csv_path, filename_field='File_name', split_field=None, label_field=None):
    metadata = {}
    with open(csv_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            filename = row.get(filename_field)
            if not filename:
                continue
            metadata[filename] = row
    return metadata


def split_filenames(filenames, metadata=None, split_field=None, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    if metadata and split_field and any(split_field in row for row in metadata.values()):
        splits = {'train': [], 'val': [], 'test': []}
        for filename in filenames:
            key = os.path.basename(filename)
            row = metadata.get(key) or metadata.get(filename)
            if row is None:
                continue
            split_value = str(row.get(split_field, '')).lower()
            if split_value in {'train', 'training', 'tr'}:
                splits['train'].append(filename)
            elif split_value in {'val', 'validation', 'valid'}:
                splits['val'].append(filename)
            elif split_value in {'test'}:
                splits['test'].append(filename)
            else:
                splits.setdefault('train', []).append(filename)
        return splits

    random.seed(seed)
    shuffled = filenames.copy()
    random.shuffle(shuffled)
    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return {
        'train': shuffled[:train_end],
        'val': shuffled[train_end:val_end],
        'test': shuffled[val_end:],
    }


class FlatImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, file_list=None, labels=None):
        self.root_dir = root_dir
        self.transform = transform
        self.file_list = file_list or list_image_files(root_dir)
        self.labels = labels

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        path = os.path.join(self.root_dir, filename)
        image = Image.open(path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        if self.labels is not None:
            return image, self.labels[idx]
        return image


def make_split_datasets(root_dir, csv_path=None, split_field=None, filename_field='File_name', train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42, transform=None):
    filenames = list_image_files(root_dir)
    metadata = read_csv_metadata(csv_path, filename_field=filename_field, split_field=split_field) if csv_path else None
    splits = split_filenames(filenames, metadata=metadata, split_field=split_field, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    return {
        'train': FlatImageDataset(root_dir, transform=transform, file_list=splits['train']),
        'val': FlatImageDataset(root_dir, transform=transform, file_list=splits['val']),
        'test': FlatImageDataset(root_dir, transform=transform, file_list=splits['test']),
    }
