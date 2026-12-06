"""Fit a source-balanced URL model and compare it on group-held-out records."""

import argparse
import copy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from evaluate_cross_source import DATA, ROOT, clean, lines
from prepare import assign_splits, fit_features, load_data
from train import DEVICE, Detector
from url_features import FEATURES

OUTPUT = ROOT / "url_demo_results_balanced"
SPLITS = ROOT / "validation_data" / "balanced_splits.csv.gz"
TARGET_RECALL = .90


def load_extra_sources():
    iscx = clean(pd.concat([lines("benign.csv", 0), lines("phishing.csv", 1)],
                           ignore_index=True)).assign(source="ISCX")
    rows = []
    for part in ("train", "test"):
        for line in (DATA / f"storm-{part}.csv").read_text(encoding="utf-8-sig").splitlines():
            tag, delimiter, url = line.partition("\t")
            if delimiter and tag in {"1", "-1"}:
                rows.append((url, int(tag == "1")))
    storm = clean(pd.DataFrame(rows, columns=["url", "label"])).assign(source="PhishStorm")
    return pd.concat([iscx, storm], ignore_index=True)


def load_external(excluded):
    with ZipFile(DATA / "phiusiil.zip") as archive:
        name = next(name for name in archive.namelist() if name.endswith(".csv"))
        raw = pd.read_csv(archive.open(name), usecols=["URL", "label"]).rename(columns={"URL": "url"})
    raw["label"] = 1 - raw.label
    frame = clean(raw)
    return frame[~frame.group.isin(excluded)].assign(source="PhiUSIIL", split="external_test")


def build_splits():
    with ZipFile(ROOT / "dataset.zip") as archive:
        frames, _, _ = load_data(archive)
    raw = frames["mlp"]
    original = clean(raw[["url", "label"]]).merge(raw[["url", "split"]], on="url",
                                                 validate="one_to_one").assign(source="Zenodo")
    extra = load_extra_sources()
    extra = extra[~extra.group.isin(original.group)]
    conflicts = extra.groupby("url").label.transform("nunique") > 1
    extra = assign_splits(extra.loc[~conflicts].drop_duplicates("url"))
    combined = pd.concat([original, extra], ignore_index=True)
    external = load_external(combined.group)
    if external.label.nunique() != 2:
        raise ValueError("The external PhiUSIIL holdout must contain both classes.")
    combined = pd.concat([combined, external], ignore_index=True)
    if combined.groupby("group").split.nunique().max() != 1:
        raise ValueError("Domain groups overlap across splits")
    combined["group_id"] = pd.factorize(combined.group, sort=True)[0]
    combined = combined[["source", "split", "group_id", "label", *FEATURES]]
    combined.to_csv(SPLITS, index=False, compression={"method":"gzip", "mtime":0})
    return combined


def matrix(frame, stats):
    columns = stats["columns"]
    values = frame[columns].to_numpy(dtype=np.float32)
    means = np.array([stats["mean"][key] for key in columns], dtype=np.float32)
    scales = np.array([stats["scale"][key] for key in columns], dtype=np.float32)
    return torch.from_numpy((values - means) / scales)


@torch.inference_mode()
def predict(model, features):
    model.eval()
    scores = [model(torch.empty(len(batch), 0, device=DEVICE), batch.to(DEVICE)).sigmoid().cpu()
              for batch in features.split(4096)]
    return torch.cat(scores).numpy()


def selection_threshold(frame, scores):
    # Give each source equal weight in the positive-class recall estimate.
    positives = frame.loc[frame.label.eq(1), ["source"]].copy()
    positives["score"] = scores[frame.label.eq(1)]
    positives["weight"] = 1 / positives.groupby("source").source.transform("size")
    positives = positives.sort_values("score", ascending=False)
    coverage = positives.weight.cumsum() / positives.weight.sum()
    return float(positives.loc[coverage.ge(TARGET_RECALL), "score"].iloc[0])


def compare(frame, scores, threshold):
    result = []
    for source, rows in frame.assign(score=scores).groupby("source", sort=True):
        pred = rows.score.ge(threshold)
        tn, fp, fn, tp = confusion_matrix(rows.label, pred, labels=[0, 1]).ravel()
        complex_benign = rows.label.eq(0) & (
            rows.path_segments.gt(0) | rows.query_length.gt(0))
        result.append(dict(source=source, urls=len(rows), groups=rows.group_id.nunique(),
                           accuracy=(tn+tp)/len(rows), recall=tp/(tp+fn) if tp+fn else np.nan,
                           fpr=fp/(fp+tn) if fp+tn else np.nan, fp=int(fp), fn=int(fn),
                           complex_benign=int(complex_benign.sum()),
                           complex_benign_fpr=pred[complex_benign].mean()))
    return pd.DataFrame(result)


def write_demo_metrics(comparison, counts):
    row = comparison.loc[
        comparison.source.eq("Zenodo") & comparison.model.eq("balanced")
        & comparison.operating_point.eq("deployed_or_selected")
    ].iloc[0]
    positives = counts.loc[
        counts.source.eq("Zenodo") & counts.split.eq("test") & counts.label.eq(1), "urls"
    ].sum()
    tp = int(positives - row.fn)
    metrics = {
        "accuracy": float(row.accuracy),
        "recall": float(row.recall),
        "f1": 2 * tp / (2 * tp + int(row.fp + row.fn)),
        "split_counts": {"test": int(row.urls)},
    }
    (OUTPUT / "mlp_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def run_training(train_rows, validation):
    # Keep the raw features for both training and evaluation; fit scaling on Train only.
    _, stats = fit_features(train_rows, list(FEATURES))
    training = matrix(train_rows, stats).to(DEVICE)
    truth = torch.tensor(train_rows.label.to_numpy(), device=DEVICE, dtype=torch.float32)
    val_features = matrix(validation, stats)
    # Source/class/URL-shape strata get equal total weight. Within a stratum,
    # soften the contribution of domains with unusually many URL paths.
    groups = train_rows.assign(deep=train_rows.path_segments.gt(0) | train_rows.query_length.gt(0))
    strata = ["source", "label", "deep"]
    group_count = groups.groupby([*strata, "group_id"]).label.transform("size")
    weights = groups.assign(weight=1 / np.sqrt(group_count))
    probability = torch.tensor((weights.weight /
        weights.groupby(strata).weight.transform("sum")).to_numpy(), dtype=torch.double)
    generator = torch.Generator().manual_seed(461)
    torch.manual_seed(461)
    model = Detector("mlp", len(FEATURES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()
    best = None
    history = []
    for epoch in range(1, 19):
        model.train()
        indices = torch.multinomial(probability, min(len(training), 131072), replacement=True,
                                    generator=generator)
        for group in indices.split(1024):
            batch = group.to(DEVICE)
            optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                loss = criterion(model(torch.empty(len(batch), 0, device=DEVICE), training[batch]),
                                 truth[batch])
                loss.backward()
            optimizer.step()
        scores = predict(model, val_features)
        threshold = selection_threshold(validation, scores)
        results = compare(validation, scores, threshold)
        macro_fpr = float(results.fpr.mean())
        macro_recall = float(results.recall.mean())
        history.append(dict(epoch=epoch, threshold=threshold, macro_fpr=macro_fpr,
                            macro_recall=macro_recall))
        print(f"Epoch {epoch}: validation macro FPR {macro_fpr:.2%}, recall {macro_recall:.2%}",
              flush=True)
        if best is None or macro_fpr < best[0]:
            best = macro_fpr, epoch, threshold, copy.deepcopy(model.state_dict())
        if epoch - best[1] >= 6:
            break
    model.load_state_dict(best[3])
    return dict(model="mlp", width=len(FEATURES), state_dict=model.cpu().state_dict(),
                preprocessing=stats, threshold=best[2], epoch=best[1]), history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, help="Prepared CSV or CSV.gz from the submission ZIP")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    frame = pd.read_csv(args.splits) if args.splits else build_splits()
    training = frame[frame.split.eq("train")]
    validation = frame[frame.split.eq("validation")]
    test = frame[frame.split.isin(["test", "external_test"])]
    counts = frame.groupby(["source", "split", "label"]).size().rename("urls").reset_index()
    print(counts.to_string(index=False), flush=True)
    counts.to_csv(OUTPUT / "split_counts.csv", index=False)
    candidate, history = run_training(training, validation)
    torch.save(candidate, OUTPUT / "mlp.pt")
    pd.DataFrame(history).to_csv(OUTPUT / "validation_history.csv", index=False)
    current = torch.load(ROOT / "url_demo_results_normalized" / "mlp.pt", map_location="cpu",
                         weights_only=True)
    records = []
    for name, checkpoint in (("current", current), ("balanced", candidate)):
        model = Detector("mlp", len(FEATURES)).to(DEVICE)
        model.load_state_dict(checkpoint["state_dict"])
        stats = checkpoint["preprocessing"]
        threshold = selection_threshold(validation, predict(model, matrix(validation, stats)))
        scores = predict(model, matrix(test, stats))
        for mode, point in [("deployed_or_selected", checkpoint["threshold"]),
                            ("same_validation_recall_target", threshold)]:
            row = compare(test, scores, point)
            records.append(row.assign(model=name, operating_point=mode, threshold=point))
    comparison = pd.concat(records, ignore_index=True)
    comparison.to_csv(OUTPUT / "comparison.csv", index=False)
    write_demo_metrics(comparison, counts)
    summary = {"target_macro_validation_recall": TARGET_RECALL,
               "train_urls": len(training), "validation_urls": len(validation),
               "test_urls": len(test), "selected_epoch": candidate["epoch"],
               "external_holdout": sorted(frame.loc[frame.split.eq("external_test"),"source"].unique())}
    (OUTPUT / "experiment.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
