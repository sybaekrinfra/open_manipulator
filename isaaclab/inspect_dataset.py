"""Inspect dataset provenance, labels, lengths and shapes without starting Isaac Sim."""

import argparse
import json

import h5py
import numpy as np

from dataset import open_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    with open_dataset(args.dataset) as file:
        print(json.dumps(json.loads(file.attrs["metadata"]), indent=2, ensure_ascii=False))
        for name, episode in file["data"].items():
            print(f"\n{name}: complete={episode.attrs.get('complete')}, "
                  f"success={episode.attrs.get('success', 'unlabelled')}, "
                  f"samples={episode.attrs.get('num_samples', 'unfinished')}")
            def show(path, value):
                if isinstance(value, h5py.Dataset):
                    print(f"  {path}: {value.shape} {value.dtype}")
                    if path == "actions" and not np.isfinite(value[()]).all():
                        raise ValueError("Non-finite actions")
            episode.visititems(show)


if __name__ == "__main__":
    main()
