"""Build the assignment dataset (data/) from the Social-Mesh corpus.

Run from the repository, with the analysis environment that has pandas:

    ..\\analysis\\.venv-gpu\\Scripts\\python.exe prepare_dataset.py

Reads  ../data/export/buzzer-eda/annotation-sample.csv, annotation-sample-round2.csv   accounts judged for training
       ../data/export/buzzer-eda/gold-test/gold-test-key.csv                          accounts of the independent test set
       ../data/corpus/audit/buzzer-labels.csv                                         final training labels
       ../data/labels/gold-test/gold-test-{A,B}-filled.csv                            test labels of both annotators
       ../data/export/buzzer-eda/accounts.csv, account-extra.csv                      behaviour and network features
       ../data/export/dataset-all/messages.csv.gz                                     message texts
Writes data/accounts.csv            one row per account: split, labels, features
       data/messages.csv.gz         the messages of those accounts (at most MAX_PER_ACCOUNT each)

Only pseudonymous keys leave the corpus: no user names, no message or post ids (thread ids are re-hashed), @mentions are
replaced by @user and links are cut to their domain.
"""

import csv
import gzip
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "analysis"))
import train_buzzer as tb  # noqa: E402

EDA = ROOT / "data/export/buzzer-eda"
OUT = HERE / "data"
MAX_PER_ACCOUNT = 300
MAX_CHARS = 1000
MENTION = re.compile(r"@[\w.]+")
URL = re.compile(r"https?://(?:www\.)?([^/\s]+)\S*")
FEATURES = tb.BASE + tb.EXTRA


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(exist_ok=True)
    train_keys = pd.concat([read(EDA / "annotation-sample.csv").assign(round="1"),
                            read(EDA / "annotation-sample-round2.csv").assign(round="2")])[["authorKey", "sampled_from", "round"]]
    final = read(ROOT / "data/corpus/audit/buzzer-labels.csv")
    train = train_keys.merge(final[["authorKey", "buzzer_label", "buzzer_type", "annotators"]], on="authorKey", how="left")
    train = train.rename(columns={"buzzer_label": "label", "buzzer_type": "label_type", "annotators": "label_source"})
    train["split"] = "latih"

    key = read(EDA / "gold-test/gold-test-key.csv")
    a = read(ROOT / "data/labels/gold-test/gold-test-A-filled.csv")[["authorKey", "buzzer_label"]].rename(columns={"buzzer_label": "label_A"})
    b = read(ROOT / "data/labels/gold-test/gold-test-B-filled.csv")[["authorKey", "buzzer_label"]].rename(columns={"buzzer_label": "label_B"})
    gold = key[["authorKey"]].merge(a, on="authorKey").merge(b, on="authorKey")
    gold["label"] = gold["label_A"].where(gold["label_A"] == gold["label_B"], "")
    gold["label_source"] = "A=B"
    gold["sampled_from"], gold["round"], gold["split"] = "gold_test", "", "uji_gold"
    accounts = pd.concat([train, gold], ignore_index=True).fillna("")
    assert accounts["authorKey"].is_unique, "an account is in both training and test"

    features = tb.load_features()
    keep = ["authorKey", "platform", "community_id"] + FEATURES
    accounts = accounts.merge(features[keep], on="authorKey", how="left")
    accounts["community_id"] = accounts["community_id"].fillna("")
    columns = ["authorKey", "platform", "split", "round", "sampled_from", "label", "label_type", "label_source", "label_A", "label_B",
               "community_id"] + FEATURES
    accounts = accounts[columns]

    wanted = set(accounts["authorKey"])
    count = {}
    csv.field_size_limit(10 ** 9)
    with gzip.open(ROOT / "data/export/dataset-all/messages.csv.gz", "rt", encoding="utf-8", newline="") as source, \
            gzip.open(OUT / "messages.csv.gz", "wt", encoding="utf-8", newline="") as target:
        reader = csv.reader(source)
        header = next(reader)
        at = {name: header.index(name) for name in header}
        writer = csv.writer(target)
        writer.writerow(["authorKey", "platform", "source_type", "thread", "created_at", "time_precision", "text", "like_count",
                         "reply_count", "cluster_size", "cluster_authors", "model_labels"])
        for row in reader:
            author = row[at["authorKey"]]
            if author not in wanted or count.get(author, 0) >= MAX_PER_ACCOUNT:
                continue
            text = URL.sub(lambda m: f"<url:{m.group(1).lower()}>", MENTION.sub("@user", " ".join(row[at["text"]].split())))[:MAX_CHARS]
            if not text:
                continue
            count[author] = count.get(author, 0) + 1
            thread = hashlib.sha256(row[at["thread_id"]].encode()).hexdigest()[:12]
            writer.writerow([author, row[at["platform"]], row[at["source_type"]], thread, row[at["created_at"]], row[at["time_precision"]],
                             text, row[at["like_count"]], row[at["reply_count"]], row[at["cluster_size"]], row[at["cluster_authors"]],
                             row[at["model_labels"]]])
    accounts["messages_in_file"] = accounts["authorKey"].map(count).fillna(0).astype(int)
    accounts.to_csv(OUT / "accounts.csv", index=False, encoding="utf-8")
    print(f"{len(accounts)} accounts ({accounts['split'].value_counts().to_dict()}), {sum(count.values())} messages -> {OUT}")
    missing = int((accounts["messages_in_file"] == 0).sum())
    if missing:
        print(f"warning: {missing} accounts have no message in the file")


if __name__ == "__main__":
    main()
