"""Generate a local 'visual' parquet for verl-agent Sokoban (offline, no HF download).

Mirics examples/data_preprocess/prepare.py --mode visual output schema, but uses a
tiny dummy PIL image since the Sokoban environment supplies the real observation image
at rollout time (env obs['image']), so the parquet image is only a placeholder.
"""
import os
import argparse
from PIL import Image
import datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='visual', choices=['visual', 'text'])
    parser.add_argument('--local_dir', default=os.path.expanduser('~/data/verl-agent'))
    parser.add_argument('--train_data_size', default=256, type=int)
    parser.add_argument('--val_data_size', default=256, type=int)
    args = parser.parse_args()

    args.local_dir = os.path.join(args.local_dir, args.mode)
    os.makedirs(args.local_dir, exist_ok=True)

    # tiny dummy image placeholder
    dummy = Image.new('RGB', (8, 8), (0, 0, 0))

    def make_row(split, idx):
        if args.mode == 'visual':
            return {
                "data_source": args.mode,
                "prompt": [{"role": "user", "content": "<image>"}],
                "images": [dummy],
                "ability": "agent",
                "extra_info": {"split": split, "index": idx},
            }
        else:
            return {
                "data_source": args.mode,
                "prompt": [{"role": "user", "content": ""}],
                "ability": "agent",
                "extra_info": {"split": split, "index": idx},
            }

    train = datasets.Dataset.from_list(
        [make_row('train', i) for i in range(args.train_data_size)]
    )
    test = datasets.Dataset.from_list(
        [make_row('test', i) for i in range(args.val_data_size)]
    )
    train.to_parquet(os.path.join(args.local_dir, 'train.parquet'))
    test.to_parquet(os.path.join(args.local_dir, 'test.parquet'))
    print(f"Wrote {args.train_data_size} train / {args.val_data_size} val rows to {args.local_dir}")


if __name__ == '__main__':
    main()
