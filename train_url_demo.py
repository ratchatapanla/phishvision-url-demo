from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pandas as pd

from prepare import fit_features, load_data
from train import train
from url_features import FEATURES, url_features

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / "url_demo_results_normalized"
    output.mkdir(exist_ok=True)
    with ZipFile(ROOT / "dataset.zip") as archive:
        frames, _, _ = load_data(archive)
        source = frames["mlp"]
        indices, extracted = [], []
        for index, url in source.url.items():
            try:
                row = url_features(url)
            except ValueError:
                continue
            indices.append(index)
            extracted.append(row)
        frame = source.loc[indices, ["label", "split"]].join(
            pd.DataFrame(extracted, index=indices, columns=FEATURES))
        print(f"Using {len(frame):,} URLs; excluded {len(source) - len(frame)} unparseable URLs.",
              flush=True)
        frame, stats = fit_features(frame, list(FEATURES))
        train("mlp", frame, archive, SimpleNamespace(batch=256, epochs=18), output, stats)


if __name__ == "__main__":
    main()
