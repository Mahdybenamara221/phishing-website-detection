"""Builds phishing_detection.ipynb from the cells below (run once; the notebook is the deliverable)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


# ---------------------------------------------------------------- 0. Title
md(r"""
# Phishing Website Detection with Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mahdybenamara221/phishing-website-detection/blob/main/phishing_detection.ipynb)

**Project 2 — Deep Learning Projects for Cybersecurity**

**Authors:** Mahdi Ben Amara & Iyed Ben Aissa

**Goal.** Decide whether a website is **phishing** or **legitimate** from 30 properties of its URL, domain and page
(SSL state, URL length, age of the domain, …), and find out **which properties matter most**.

**Dataset.** [UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) — 11,055 websites collected
from PhishTank, MillerSmiles and Google search, 30 features each, 2 classes.

**Model.** A fully connected neural network (MLP) in PyTorch, compared with classical baselines.

| # | Section |
|---|---------|
| 1 | Setup |
| 2 | Loading the data |
| 3 | Exploratory data analysis |
| 4 | Data cleaning: duplicates and conflicting labels |
| 5 | Preprocessing and leak-free split |
| 6 | Baseline models |
| 7 | Deep learning model (MLP) |
| 8 | Evaluation on the test set |
| 9 | Robustness: 5 random seeds |
| 10 | Why deduplication matters: the leakage experiment |
| 11 | Which properties matter most? |
| 12 | Conclusions |

> Runs end to end on Google Colab (CPU is enough, about 1 minute) or locally. The dataset is downloaded automatically.
""")

# ---------------------------------------------------------------- 1. Setup
md("""
## 1. Setup

Imports, a fixed random seed for reproducibility, and the compute device (GPU if available, otherwise CPU).
""")
code(r"""
import io
import os
import random
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    # Fix every source of randomness so results are reproducible
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed()

# The model is tiny, so CPU is fast; use a CUDA GPU if Colab provides one
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sns.set_theme(style="whitegrid")
print("PyTorch", torch.__version__, "| device:", DEVICE)
""")

# ---------------------------------------------------------------- 2. Loading
md("""
## 2. Loading the data

The dataset is distributed as a zip containing an ARFF file (`Training Dataset.arff`).
We download it from UCI and parse the ARFF format by hand: the header lists the 31 attributes (30 features + `Result`)
and the `@data` section holds one comma-separated row per website.
""")
code(r"""
DATA_URL = "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip"
ARFF_NAME = "Training Dataset.arff"


def load_arff_text() -> str:
    # Use a local copy if present (e.g. data/Training Dataset.arff), otherwise download the zip
    for path in [ARFF_NAME, os.path.join("data", ARFF_NAME)]:
        if os.path.exists(path):
            with open(path) as f:
                return f.read()
    with urllib.request.urlopen(DATA_URL) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    return archive.read(ARFF_NAME).decode("utf-8")


def parse_arff(text: str) -> pd.DataFrame:
    header, data = text.split("@data")
    columns = [line.split()[1] for line in header.splitlines() if line.lower().startswith("@attribute")]
    rows = [list(map(int, line.split(","))) for line in data.split() if line.strip()]
    return pd.DataFrame(rows, columns=columns)


raw = parse_arff(load_arff_text())
print("Shape:", raw.shape)
raw.head()
""")

# ---------------------------------------------------------------- 3. EDA
md("""
## 3. Exploratory data analysis

All features are already **encoded as integers**: `-1` = suspicious/phishing-like, `1` = legitimate-like and,
for some features, `0` = in between. The target `Result` uses `-1` for **phishing** and `1` for **legitimate**.
""")
code(r"""
# Missing values and value sets per column
print("Missing values:", raw.isna().sum().sum())
value_sets = raw.apply(lambda c: sorted(c.unique()))
print(value_sets.astype(str).value_counts().rename("number of columns"))
""")
code(r"""
# Class balance
counts = raw["Result"].map({-1: "phishing", 1: "legitimate"}).value_counts()
print(counts, "\n")
print((counts / counts.sum()).round(3))
counts.plot.bar(color=["tab:green", "tab:red"], rot=0, title="Class balance (raw data)")
plt.ylabel("websites")
plt.show()
""")
md("""
The classes are mildly imbalanced (≈56 % legitimate / 44 % phishing), so we use **stratified** splits and report
precision, recall, F1 and ROC-AUC in addition to accuracy.
""")
code(r"""
# Correlation of each feature with the target (positive = more typical of legitimate sites)
corr = raw.corr()["Result"].drop("Result").sort_values()
plt.figure(figsize=(7, 8))
corr.plot.barh(color=np.where(corr > 0, "tab:green", "tab:red"))
plt.title("Correlation of each feature with the label (1 = legitimate)")
plt.xlabel("Pearson correlation")
plt.tight_layout()
plt.show()
""")
md("""
Two features dominate linearly: **`SSLfinal_State`** and **`URL_of_Anchor`** (|r| ≈ 0.7). Several features
(`Favicon`, `popUpWidnow`, `Iframe`, `RightClick`) have almost no linear relation with the label, but they could
still matter in combination with others, which is what the neural network can capture.
""")

# ---------------------------------------------------------------- 4. Cleaning
md("""
## 4. Data cleaning: duplicates and conflicting labels

Because each website is summarised by 30 features that take only 2 or 3 values, many different websites end up
with **exactly the same row**. This is the most important issue in this dataset.
""")
code(r"""
features = [c for c in raw.columns if c != "Result"]

n_dup_rows = raw.duplicated().sum()
n_dup_vectors = raw.duplicated(subset=features).sum()
labels_per_vector = raw.groupby(features)["Result"].nunique()
n_conflicts = (labels_per_vector > 1).sum()

print(f"Exact duplicate rows:              {n_dup_rows:5d} ({n_dup_rows / len(raw):.1%} of the data)")
print(f"Duplicate feature vectors:         {n_dup_vectors:5d}")
print(f"Feature vectors with BOTH labels:  {n_conflicts:5d}")
""")
md("""
* **47 % of the rows are exact copies** of another row. With a naive random split, most test rows would also be
  in the training set, so the test score would measure memorisation, not generalisation (see Section 10).
* **64 feature vectors appear with both labels**: the 30 features cannot tell these websites apart, which puts a
  small ceiling on the achievable accuracy.

**Decision.**
1. Drop exact duplicate rows (they add no information).
2. Keep the conflicting pairs (they are real ambiguity), but make sure that **identical feature vectors always land
   in the same split** by splitting on *groups* (one group = one distinct feature vector).
""")
code(r"""
df = raw.drop_duplicates().reset_index(drop=True)

# One group id per distinct feature vector: both rows of a conflicting pair share the same id
df["group"] = df.groupby(features, sort=False).ngroup()

print("Rows after removing exact duplicates:", len(df))
print("Distinct feature vectors (groups):   ", df["group"].nunique())
print(df["Result"].map({-1: "phishing", 1: "legitimate"}).value_counts(normalize=True).round(3))
""")
md("""
Deduplication removed far more legitimate rows than phishing rows: the class balance **flips** from 56 % legitimate
to 52 % phishing. Legitimate sites look much more alike in this feature space than phishing sites do.
""")

# ---------------------------------------------------------------- 5. Preprocessing
md("""
## 5. Preprocessing and leak-free split

**Target.** We map `phishing → 1` (the positive class we want to detect) and `legitimate → 0`.

**Features.** The values are categories, not quantities. Binary features stay as one column (`-1/1`).
Ternary features (`-1/0/1`) are **one-hot encoded** so the network does not assume that `0` lies "halfway" between
the two other values. This gives 46 input columns.

**Split.** 70 % train / 15 % validation (for early stopping and model selection) / 15 % test (touched only once),
using `GroupShuffleSplit` on the feature-vector groups.
""")
code(r"""
y_all = (df["Result"] == -1).astype(int).values  # 1 = phishing, 0 = legitimate
groups = df["group"].values

ternary = [c for c in features if df[c].nunique() == 3]
binary = [c for c in features if c not in ternary]
X_df = pd.get_dummies(df[features], columns=ternary, dtype=float)
X_all = X_df.values.astype(np.float32)
feature_names = list(X_df.columns)
print(f"{len(binary)} binary + {len(ternary)} ternary features -> {X_all.shape[1]} input columns")


def group_split(idx, test_size, seed):
    # Split the row indices `idx` so that no group (feature vector) is shared between the two parts
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a, b = next(gss.split(idx, y_all[idx], groups[idx]))
    return idx[a], idx[b]


def make_split(seed=SEED):
    idx = np.arange(len(df))
    train_val, test = group_split(idx, 0.15, seed)
    train, val = group_split(train_val, 0.15 / 0.85, seed)
    return train, val, test


train_idx, val_idx, test_idx = make_split()
X_train, y_train = X_all[train_idx], y_all[train_idx]
X_val, y_val = X_all[val_idx], y_all[val_idx]
X_test, y_test = X_all[test_idx], y_all[test_idx]

# Sanity checks: no shared feature vector between splits, similar class balance everywhere
assert not set(groups[train_idx]) & set(groups[test_idx])
assert not set(groups[val_idx]) & set(groups[test_idx])
assert not set(groups[train_idx]) & set(groups[val_idx])
for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name:5s}: {len(y):5d} rows, {y.mean():.1%} phishing")
""")

# ---------------------------------------------------------------- 6. Baselines
md("""
## 6. Baseline models

Before building a neural network we need reference points: a **logistic regression** (linear model) and a
**random forest** (strong non-linear model for tabular data). The MLP should at least beat the linear model.
""")
code(r"""
def metrics(y_true, prob, threshold=0.5):
    # All the metrics we report, from predicted phishing probabilities
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
    }


baselines = {
    "Logistic regression": LogisticRegression(max_iter=2000),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
}
results = {}
for name, model in baselines.items():
    model.fit(X_train, y_train)
    results[name] = metrics(y_val, model.predict_proba(X_val)[:, 1])

pd.DataFrame(results).T.round(4)  # validation scores
""")

# ---------------------------------------------------------------- 7. MLP
md("""
## 7. Deep learning model (MLP)

### 7.1 Architecture

A feed-forward network with two hidden layers. Each hidden block is
`Linear → BatchNorm → ReLU → Dropout`:

* **BatchNorm** stabilises and speeds up training.
* **Dropout** and **weight decay** (L2 penalty in AdamW) fight overfitting, which is a real risk here:
  after deduplication only ≈4,100 training rows remain.
* The output is a single **logit**; `BCEWithLogitsLoss` applies the sigmoid internally in a numerically stable way.
""")
code(r"""
class PhishingMLP(nn.Module):
    def __init__(self, n_inputs, hidden=(128, 64), dropout=0.3):
        super().__init__()
        layers, prev = [], n_inputs
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))  # one logit: P(phishing) = sigmoid(logit)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


print(PhishingMLP(X_train.shape[1]))
print("Trainable parameters:", sum(p.numel() for p in PhishingMLP(X_train.shape[1]).parameters()))
""")
md("""
### 7.2 Training loop with early stopping

We train with mini-batches, monitor the validation loss after each epoch and keep the weights of the best epoch.
Training stops when the validation loss has not improved for `patience` epochs.
""")
code(r"""
@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    logits = model(torch.as_tensor(X, dtype=torch.float32, device=DEVICE))
    return torch.sigmoid(logits).cpu().numpy()


def train_mlp(X_tr, y_tr, X_va, y_va, hidden=(128, 64), dropout=0.3, lr=1e-3, weight_decay=1e-4,
              batch_size=64, max_epochs=200, patience=15, seed=SEED, verbose=True):
    set_seed(seed)
    model = PhishingMLP(X_tr.shape[1], hidden, dropout).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32)),
                        batch_size=batch_size, shuffle=True,
                        drop_last=True)  # avoid a final batch of 1 row, which BatchNorm cannot handle
    Xv = torch.tensor(X_va, device=DEVICE)
    yv = torch.tensor(y_va, dtype=torch.float32, device=DEVICE)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        # --- one pass over the training data
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)

        # --- validation
        model.eval()
        with torch.no_grad():
            logits = model(Xv)
            val_loss = loss_fn(logits, yv).item()
            val_acc = ((logits > 0).float() == yv).float().mean().item()
        history["train_loss"].append(total / len(loader.dataset))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # --- early stopping on validation loss
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    if verbose:
        print(f"Stopped after {epoch} epochs; best epoch = {best_epoch} (val loss {best_loss:.4f})")
    return model, history, best_epoch
""")
md("""
### 7.3 Hyperparameter search

A small grid over the network width, dropout rate and learning rate. Models are compared on the **validation set
only**; the test set stays untouched.
""")
code(r"""
grid = [
    {"hidden": (64, 32), "dropout": 0.2, "lr": 1e-3},
    {"hidden": (128, 64), "dropout": 0.3, "lr": 1e-3},
    {"hidden": (256, 128), "dropout": 0.3, "lr": 1e-3},
    {"hidden": (256, 128), "dropout": 0.5, "lr": 1e-3},
    {"hidden": (128, 64), "dropout": 0.3, "lr": 3e-3},
    {"hidden": (256, 128, 64), "dropout": 0.3, "lr": 1e-3},
]
search = []
for params in grid:
    model, hist, best_epoch = train_mlp(X_train, y_train, X_val, y_val, verbose=False, **params)
    m = metrics(y_val, predict_proba(model, X_val))
    search.append({**params, "best_epoch": best_epoch, "val_loss": min(hist["val_loss"]),
                   "val_acc": m["accuracy"], "val_f1": m["f1"], "val_auc": m["roc_auc"]})
search = pd.DataFrame(search).sort_values("val_loss")
search.round(4)
""")
code(r"""
# Retrain the best configuration (lowest validation loss) and plot its learning curves
best_params = search.iloc[0][["hidden", "dropout", "lr"]].to_dict()
print("Best configuration:", best_params)
mlp, history, best_epoch = train_mlp(X_train, y_train, X_val, y_val, **best_params)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["train_loss"], label="train")
axes[0].plot(history["val_loss"], label="validation")
axes[0].axvline(best_epoch - 1, color="grey", ls="--", label="best epoch")
axes[0].set(title="Loss (binary cross-entropy)", xlabel="epoch")
axes[0].legend()
axes[1].plot(history["val_acc"], color="tab:orange")
axes[1].axvline(best_epoch - 1, color="grey", ls="--")
axes[1].set(title="Validation accuracy", xlabel="epoch")
plt.tight_layout()
plt.show()
""")
md("""
The validation loss reaches its minimum after about 15 epochs and then rises while the training loss keeps
falling: the classic sign of overfitting. Early stopping keeps the weights from the best epoch.
""")

# ---------------------------------------------------------------- 8. Evaluation
md("""
## 8. Evaluation on the test set

The test set is used **once**, for the final comparison of the three models.
""")
code(r"""
test_probs = {
    "Logistic regression": baselines["Logistic regression"].predict_proba(X_test)[:, 1],
    "Random forest": baselines["Random forest"].predict_proba(X_test)[:, 1],
    "MLP (deep learning)": predict_proba(mlp, X_test),
}
test_results = pd.DataFrame({name: metrics(y_test, p) for name, p in test_probs.items()}).T
test_results.round(4)
""")
code(r"""
mlp_pred = (test_probs["MLP (deep learning)"] >= 0.5).astype(int)
print(classification_report(y_test, mlp_pred, target_names=["legitimate", "phishing"], digits=4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
cm = confusion_matrix(y_test, mlp_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["legitimate", "phishing"], yticklabels=["legitimate", "phishing"])
axes[0].set(title="MLP confusion matrix (test)", xlabel="predicted", ylabel="actual")
for name, p in test_probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[1].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[1].set(title="ROC curves (test)", xlabel="false positive rate", ylabel="true positive rate")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"Missed phishing sites (false negatives): {fn} of {fn + tp}")
print(f"Legitimate sites flagged (false positives): {fp} of {fp + tn}")
""")

# ---------------------------------------------------------------- 9. Robustness
md("""
## 9. Robustness: 5 random seeds

A single split of ≈880 test rows can be lucky or unlucky. We repeat the **whole pipeline** (new group split,
training of the three models) with 5 different seeds and report the mean ± standard deviation.
""")
code(r"""
rows = []
for seed in range(5):
    tr, va, te = make_split(seed)
    lr_model = LogisticRegression(max_iter=2000).fit(X_all[tr], y_all[tr])
    rf_model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1).fit(X_all[tr], y_all[tr])
    nn_model, _, _ = train_mlp(X_all[tr], y_all[tr], X_all[va], y_all[va], seed=seed, verbose=False, **best_params)
    for name, prob in [("Logistic regression", lr_model.predict_proba(X_all[te])[:, 1]),
                       ("Random forest", rf_model.predict_proba(X_all[te])[:, 1]),
                       ("MLP (deep learning)", predict_proba(nn_model, X_all[te]))]:
        rows.append({"model": name, "seed": seed, **metrics(y_all[te], prob)})

seeds_df = pd.DataFrame(rows)
summary = seeds_df.groupby("model")[["accuracy", "f1", "roc_auc"]].agg(["mean", "std"])
summary.round(4)
""")

# ---------------------------------------------------------------- 10. Leakage
md("""
## 10. Why deduplication matters: the leakage experiment

What score would we have reported with the naive approach — a plain random split of the **raw** 11,055 rows?
""")
code(r"""
X_raw = pd.get_dummies(raw[features], columns=ternary, dtype=float)[feature_names].values.astype(np.float32)
y_raw = (raw["Result"] == -1).astype(int).values

Xtr, Xte, ytr, yte = train_test_split(X_raw, y_raw, test_size=0.15, stratify=y_raw, random_state=SEED)
Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.15 / 0.85, stratify=ytr, random_state=SEED)

# How many naive test rows also appear (identically) in the naive training set?
train_rows = set(map(bytes, Xtr))
leaked = np.mean([bytes(r) in train_rows for r in Xte])
print(f"Naive split: {leaked:.1%} of test rows are also in the training set")

naive_mlp, _, _ = train_mlp(Xtr, ytr, Xva, yva, verbose=False, **best_params)
naive = metrics(yte, predict_proba(naive_mlp, Xte))
honest = test_results.loc["MLP (deep learning)"]
pd.DataFrame({"naive random split (leaky)": naive, "deduplicated group split (ours)": honest}).T.round(4)
""")
md("""
With the naive split most test websites have an identical twin in the training data, so the score is optimistic:
the model is partly tested on examples it has already seen. The deduplicated, group-based split gives the honest
estimate of how the model would perform on **new** websites.
""")

# ---------------------------------------------------------------- 11. Importance
md("""
## 11. Which properties matter most?

We use **permutation importance** on the test set: shuffle one original property (all of its one-hot columns
together) and measure how much the MLP's ROC-AUC drops. A large drop means the model relies heavily on that
property. This is model-agnostic and measures what the trained network actually uses.
""")
code(r"""
# Map each original feature to its column(s) in the encoded matrix
columns_of = {f: [i for i, c in enumerate(feature_names) if c == f or c.startswith(f + "_")] for f in features}
assert all(columns_of.values())


def permutation_importance_auc(model, X, y, n_repeats=10, seed=SEED):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict_proba(model, X))
    drops = {}
    for f, cols in columns_of.items():
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, cols] = Xp[rng.permutation(len(X))][:, cols]  # shuffle the whole property
            scores.append(base - roc_auc_score(y, predict_proba(model, Xp)))
        drops[f] = (np.mean(scores), np.std(scores))
    return pd.DataFrame(drops, index=["auc_drop", "std"]).T.sort_values("auc_drop", ascending=False)


importance = permutation_importance_auc(mlp, X_test, y_test)
top = importance.head(15)[::-1]
plt.figure(figsize=(8, 6))
plt.barh(top.index, top["auc_drop"], xerr=top["std"], color="tab:blue")
plt.title("MLP permutation importance (drop in test ROC-AUC)")
plt.xlabel("ROC-AUC drop when the property is shuffled")
plt.tight_layout()
plt.show()
importance.head(10).round(4)
""")
code(r"""
# Cross-check with the random forest's impurity-based importance (summed over one-hot columns)
rf_imp = pd.Series(baselines["Random forest"].feature_importances_, index=feature_names)
rf_imp = pd.Series({f: rf_imp.iloc[cols].sum() for f, cols in columns_of.items()}).sort_values(ascending=False)

comparison = pd.DataFrame({
    "MLP rank": importance["auc_drop"].rank(ascending=False).astype(int),
    "RF rank": rf_imp.rank(ascending=False).astype(int),
}).sort_values("MLP rank")
comparison.head(10)
""")
md("""
Both models agree on the two dominant properties: **`URL_of_Anchor`** (do the page's links point to other domains or
nowhere?) and **`SSLfinal_State`** (does the site use HTTPS with a certificate from a trusted issuer, old enough?).
Shuffling either one costs the MLP 6–7 points of ROC-AUC; every other property costs less than 1 point. Next come
**`Prefix_Suffix`** (a `-` in the domain, as in `paypal-secure.com`), **`web_traffic`** and **`SFH`** (where the
page's forms submit to). Page-behaviour features such as right-click blocking or pop-ups contribute almost nothing.
The two models disagree on a few mid-ranked properties (e.g. `Shortining_Service`), which is expected when
properties are correlated.
""")

# ---------------------------------------------------------------- 12. Conclusions
md("""
## 12. Conclusions

* **Data quality was the main challenge.** 47 % of the rows are exact duplicates and 64 feature vectors carry both
  labels. We removed duplicates and split by distinct feature vector; a naive random split inflates the scores
  (Section 10).
* **The MLP clearly beats the linear baseline** (logistic regression) and performs on par with the random forest,
  showing that interactions between properties carry information that a linear model cannot use.
* **Overfitting is controlled** with dropout, weight decay, batch normalisation and early stopping; the results are
  stable across 5 random splits (Section 9).
* **Most important properties:** the share of anchor links pointing elsewhere and the SSL certificate state, far
  ahead of dashes in the domain name, web traffic and the form handler.
* **Limitations.** The features are pre-computed and coarse (2–3 values); some depend on third-party services
  (PageRank, Alexa traffic, Google index) that change over time, and the data dates from 2015, so performance on
  today's phishing pages must be checked on fresh data.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
}
nbf.write(nb, "phishing_detection.ipynb")
print("Wrote phishing_detection.ipynb with", len(cells), "cells")
