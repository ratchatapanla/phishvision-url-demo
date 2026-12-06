from pathlib import PurePosixPath
from urllib.parse import urlsplit
import ipaddress
import re

import numpy as np
import pandas as pd


def hostname(url):
    text = str(url).strip().lower()
    try:
        return (urlsplit(text if "://" in text else "//" + text).hostname or "").rstrip(".")
    except ValueError:
        return ""


def site_group(host):
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        parts = host.split(".")
        count = 3 if len(parts[-1]) == 2 and len(parts) >= 3 and parts[-2] in {
            "ac", "co", "com", "edu", "gov", "net", "org", "or"
        } else 2
        return ".".join(parts[-count:])


def assign_splits(frame):
    strata = frame.source + "_" + frame.label.astype(str)
    groups = pd.crosstab(frame.group, strata)
    counts = groups.to_numpy()
    totals = counts.sum(axis=0)
    proportions = counts / totals
    rng = np.random.default_rng(461)
    order = np.lexsort((rng.random(len(groups)), -proportions.max(axis=1)))
    targets = np.array([.70, .15, .15])[:, None]
    assigned = np.zeros((3, len(totals)))
    splits = np.empty(len(groups), dtype=int)
    for index in order:
        change = ((2 * (assigned - targets) + proportions[index]) *
                  proportions[index] / targets).sum(axis=1)
        split = int(change.argmin())
        assigned[split] += proportions[index]
        splits[index] = split
    if (assigned == 0).any():
        raise ValueError("Could not split both classes per modality without group overlap")
    labels = np.array(["train", "validation", "test"])
    return frame.assign(split=frame.group.map(pd.Series(labels[splits], index=groups.index)))

def fit_features(frame, columns):
    values = frame[columns].replace([np.inf, -np.inf], np.nan)
    medians = values[frame.split == "train"].median().fillna(0)
    values = values.fillna(medians)
    train = values[frame.split == "train"]
    means, scales = train.mean(), train.std(ddof=0).replace(0, 1)
    frame = frame.copy()
    frame["features"] = list(((values - means) / scales).to_numpy(dtype=np.float32))
    return frame, {"columns": columns, "median": medians.to_dict(),
                   "mean": means.to_dict(), "scale": scales.to_dict()}


def split_counts(frame):
    return {split: {str(k): int(v) for k, v in rows.label.value_counts().items()}
            for split, rows in frame.groupby("split")}

def image_rows(archive):
    labels = {"legitimate": 0, "phishing": 1}
    rows = []
    seen = {}
    conflicts = set()
    ignored = 0
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        label = labels.get(path.parent.name.lower())
        if label is None or "image" not in [p.lower() for p in path.parts]:
            ignored += 1
            continue
        match = re.fullmatch(r"(\d+)_(.+)", path.stem)
        if not match:
            ignored += 1
            continue
        host = hostname(match[2].split("_", 1)[0])
        if not host:
            ignored += 1
            continue
        # Include length with checksum to identify duplicate archive members.
        fingerprint = (info.CRC, info.file_size)
        if fingerprint in seen:
            if seen[fingerprint]["label"] != label:
                conflicts.add(fingerprint)
            continue
        seen[fingerprint] = dict(image=info.filename, image_id=match[1], host=host,
                                 label=label, group=site_group(host))
    rows = [row for key, row in seen.items() if key not in conflicts]
    return pd.DataFrame(rows), ignored, len(conflicts)


def empty_features(frame):
    return frame.assign(features=[np.empty(0, dtype=np.float32)] * len(frame))

def load_data(archive):
    from io import BytesIO
    name = next(n for n in archive.namelist() if n.endswith("/merged_features_final.xlsx"))
    raw = pd.read_excel(BytesIO(archive.read(name)))
    columns = [c for c in raw if c not in {"url", "label"}]
    raw_count = len(raw)
    raw["label"] = raw.label.map({"legitimate": 0, "phishing": 1})
    raw["url"] = raw.url.astype("string").str.strip()
    raw["host"] = raw.url.map(hostname, na_action="ignore").replace("", np.nan)
    raw = raw.dropna(subset=["url", "label", "host"]).copy()
    raw["label"] = raw.label.astype(int)
    raw["group"] = raw.host.map(site_group)
    raw[columns] = raw[columns].apply(pd.to_numeric, errors="coerce")
    url_conflicts = raw.groupby("url").label.transform("nunique") > 1
    urls = raw.loc[~url_conflicts].drop_duplicates("url").copy()

    images, ignored, conflicts = image_rows(archive)
    images = images.drop_duplicates("image")
    print("Preparing domain-grouped train/validation/test splits...", flush=True)
    splits = assign_splits(pd.concat([urls[["label", "group"]].assign(source="url"),
                                     images[["label", "group"]].assign(source="image")],
                                     ignore_index=True))
    mapping = splits.drop_duplicates("group").set_index("group").split
    urls["split"] = urls.group.map(mapping)
    images["split"] = images.group.map(mapping)
    url_frame, url_preprocessing = fit_features(urls, columns)

    # Filenames contain a capture number followed by host and path with slashes
    # replaced by underscores. Use only exact, unique matches with consistent labels.
    def capture_key(url):
        text = str(url)
        parsed = urlsplit(text if "://" in text else "//" + text)
        if parsed.query or parsed.fragment or not parsed.hostname:
            return None
        return (parsed.netloc + parsed.path.rstrip("/")).replace("/", "_")

    key = urls.url.map(capture_key)
    unique_urls = urls.assign(key=key).dropna(subset=["key"])
    unique_urls = unique_urls[~unique_urls.key.duplicated(keep=False)]
    candidates = images.assign(key=images.image.map(
        lambda name: PurePosixPath(name).stem.split("_", 1)[1]))
    candidates = candidates[~candidates.key.duplicated(keep=False)]
    paired = candidates[["key", "image", "split", "group", "label"]].merge(
        unique_urls, on=["key", "split", "group", "label"], validate="one_to_one")
    frames = {"mlp": url_frame, "cnn": empty_features(images),
              "resnet18": empty_features(images)}
    preprocessing = {"mlp": url_preprocessing}
    # A filename convention alone does not establish a verified URL-to-image mapping.
    # Report possible exact matches for review and train the independent baselines.
    audit = {
        "archive": archive.filename,
        "url_workbook": name,
        "url_rows_raw": raw_count,
        "url_rows_usable": len(urls),
        "url_conflicting_rows_removed": int(url_conflicts.sum()),
        "url_missing_values_by_feature": urls[columns].isna().sum().to_dict(),
        "image_rows_usable": len(images),
        "image_files_ignored": ignored,
        "image_duplicate_groups_with_conflicting_labels_removed": conflicts,
        "potential_exact_filename_matches": len(paired),
        "hybrid": "Skipped: no verified sample mapping supplied in archive",
        "split_method": "Shared domain-grouped split targeting 70/15/15 per class and modality",
        "splits": {"url": split_counts(urls), "image": split_counts(images)},
    }
    return frames, preprocessing, audit




