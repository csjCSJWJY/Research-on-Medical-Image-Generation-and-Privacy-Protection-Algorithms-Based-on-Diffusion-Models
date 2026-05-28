import argparse
import csv
import os
import random
import shutil
from pathlib import Path


def read_metadata(csv_path, filename_field='File_name', label_field='Disease'):
    metadata = {}
    with open(csv_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            filename = row.get(filename_field)
            if not filename:
                continue
            metadata[filename] = row.get(label_field, 'unknown')
    return metadata


def make_split_dirs(output_dir, splits, metadata, images_root, copy=True):
    for split_name, files in splits.items():
        for filename in files:
            if filename not in metadata:
                continue
            label = metadata[filename]
            dest_dir = os.path.join(output_dir, split_name, label)
            os.makedirs(dest_dir, exist_ok=True)
            src_path = os.path.join(images_root, filename)
            if not os.path.isfile(src_path):
                print(f"Warning: missing image {src_path}")
                continue
            dst_path = os.path.join(dest_dir, filename)
            if copy:
                shutil.copy2(src_path, dst_path)
            else:
                shutil.move(src_path, dst_path)


def split_files(filenames, train_ratio, val_ratio, test_ratio, seed=42):
    random.seed(seed)
    filenames = sorted(filenames)
    random.shuffle(filenames)
    total = len(filenames)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return {
        'train': filenames[:train_end],
        'val': filenames[train_end:val_end],
        'test': filenames[val_end:],
    }


def main():
    parser = argparse.ArgumentParser(description='Prepare train/val/test directory splits using Train.csv Disease labels.')
    parser.add_argument('--images-dir', type=str, required=True, help='Path to the flat image folder (e.g. Train/Images)')
    parser.add_argument('--csv-path', type=str, required=True, help='Path to Train.csv with Disease labels')
    parser.add_argument('--output-dir', type=str, default='Train/splits', help='Output split root directory')
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--test-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--move', action='store_true', help='Move files instead of copying')
    args = parser.parse_args()

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        raise ValueError('train_ratio + val_ratio + test_ratio must equal 1.0')

    metadata = read_metadata(args.csv_path)
    filenames = [name for name in metadata.keys() if os.path.isfile(os.path.join(args.images_dir, name))]

    if not filenames:
        raise ValueError('No matching images found in images_dir for entries in csv_path')

    splits = split_files(filenames, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
    make_split_dirs(args.output_dir, splits, metadata, args.images_dir, copy=not args.move)

    print(f"Prepared splits in {args.output_dir}")
    for split_name in ['train', 'val', 'test']:
        count = sum(len(files) for _, _, files in os.walk(os.path.join(args.output_dir, split_name)))
        print(f"  {split_name}: {count} images")

if __name__ == '__main__':
    main()
