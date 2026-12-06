from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd
import torch

from prepare import assign_splits, fit_features, hostname, load_data, site_group
from train import Detector, metrics, train
from url_features import FEATURES, url_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "validation_data"
OUTPUT = ROOT / "url_demo_results_cross_source"


def clean(frame):
    rows = []
    for row in frame.itertuples(index=False):
        try:
            values = url_features(row.url)
        except (TypeError, ValueError, AttributeError):
            continue
        group = site_group(hostname(row.url))
        if group:
            rows.append((row.url, row.label, group, *values))
    result = pd.DataFrame(rows, columns=["url", "label", "group", *FEATURES])
    conflicts = result.groupby("url").label.transform("nunique") > 1
    return result.loc[~conflicts].drop_duplicates("url")


def lines(name, label):
    rows = (DATA / name).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    return pd.DataFrame({"url": rows, "label": label})


def assess(path, frame):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    stats = checkpoint["preprocessing"]
    model = Detector(checkpoint["model"], checkpoint["width"]).eval()
    model.load_state_dict(checkpoint["state_dict"])
    features = frame[stats["columns"]].to_numpy(dtype=np.float32)
    centers = np.array([stats["mean"][key] for key in stats["columns"]], dtype=np.float32)
    scales = np.array([stats["scale"][key] for key in stats["columns"]], dtype=np.float32)
    with torch.inference_mode():
        scores = model(torch.empty(len(frame), 0), torch.from_numpy((features-centers)/scales))
        scores = scores.sigmoid().numpy()
    results = metrics(frame.label.to_numpy(), scores)
    tn, fp = results["confusion_matrix"][0]
    benign = frame.label.eq(0)
    deep = (frame.path_segments > 0) & benign
    results.update(
        urls=len(frame), domain_groups=frame.group.nunique(),
        false_positive_rate=fp / (tn+fp),
        benign_subpages=int(deep.sum()),
        benign_subpage_false_positive_rate=float((scores[deep] >= .5).mean()) if deep.any() else None,
        domain_average_false_positive_rate=float(pd.Series(scores[benign] >= .5)
            .groupby(frame.loc[benign, "group"].to_numpy()).mean().mean()),
    )
    return results


def main():
    torch.set_num_threads(4)
    OUTPUT.mkdir(exist_ok=True)
    with ZipFile(ROOT / "dataset.zip") as archive:
        frames, _, _ = load_data(archive)
        raw = frames["mlp"]
        original = clean(raw[["url","label"]]).merge(raw[["url","split"]], on="url",
                                                         validate="one_to_one")
        iscx = clean(pd.concat([lines("benign.csv", 0), lines("phishing.csv", 1)],
                               ignore_index=True))
        iscx = iscx[~iscx.group.isin(original.group)]
        iscx = assign_splits(iscx.assign(source="iscx"))
        with ZipFile(DATA / "phiusiil.zip") as uci:
            name = next(name for name in uci.namelist() if name.endswith(".csv"))
            uci_urls = pd.read_csv(uci.open(name), usecols=["URL","label"]).rename(columns={"URL":"url"})
        uci_urls["label"] = 1 - uci_urls.label
        uci_frame = clean(uci_urls)
        # Each external test excludes every domain from the other training sources.
        # RaidZone played no role in training or model selection.
        excluded = set(original.group) | set(iscx.group)
        uci_test = uci_frame[~uci_frame.group.isin(excluded | {"oncehuman.game"})]
        storm_rows = []
        for part in ("train", "test"):
            for line in (DATA / f"storm-{part}.csv").read_text(encoding="utf-8-sig").splitlines():
                tag, delimiter, url = line.partition("\t")
                if delimiter and tag in {"1", "-1"}:
                    storm_rows.append((url, int(tag == "1")))
        storm = pd.DataFrame(storm_rows, columns=["url", "label"])
        storm_test = clean(storm[["url","label"]])
        storm_test = storm_test[~storm_test.group.isin(excluded | {"oncehuman.game"})]
        merged = pd.concat([original, iscx], ignore_index=True)
        merged = merged[merged.group.ne("oncehuman.game")]
        normalized, stats = fit_features(merged, list(FEATURES))
        print("Train/validation/test counts:", merged.split.value_counts().to_dict(), flush=True)
        train("mlp", normalized, archive, SimpleNamespace(batch=512, epochs=16), OUTPUT, stats)
        tests = {"zenodo_test":original[original.split.eq("test")],
                 "iscx_domain_holdout":iscx[iscx.split.eq("test")],
                 "phiusiil_external":uci_test, "phishstorm_external":storm_test}
        checkpoints = {"current_demo":ROOT/"url_demo_results_normalized"/"mlp.pt",
                       "cross_source_candidate":OUTPUT/"mlp.pt"}
        comparison = {name:{model:assess(path, subset) for model,path in checkpoints.items()}
                      for name,subset in tests.items()}
        (OUTPUT/"comparison.json").write_text(json.dumps(comparison,indent=2), encoding="utf-8")
        rows = []
        for name, result in comparison.items():
            for model, values in result.items():
                fields = ("urls","domain_groups","accuracy","recall","false_positive_rate",
                          "benign_subpages","benign_subpage_false_positive_rate",
                          "domain_average_false_positive_rate")
                rows.append({"dataset":name,"model":model,**{field:values[field] for field in fields}})
        table = pd.DataFrame(rows)
        table.to_csv(OUTPUT/"comparison.csv",index=False)
        print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
