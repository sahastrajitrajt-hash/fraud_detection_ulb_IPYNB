# %% [markdown]
# # Intelligent Financial Fraud Detection System using Machine Learning
# **Dataset:** ULB Credit Card Fraud Detection (Kaggle) — 2,84,807 real European card
# transactions from September 2013, of which 492 are fraud (0.172%).
#
# **Method:** train / validation / test split (60 / 20 / 20). Models are trained on the
# training set, compared and tuned on the validation set, and the final result is
# reported once on the untouched test set.
#
# Run every cell in order (Google Colab or Jupyter).

# %%
# 1. Install and import libraries
# In Colab, uncomment the next line the first time you run this notebook:
# !pip install xgboost imbalanced-learn scikit-learn pandas numpy matplotlib seaborn joblib

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
RANDOM_STATE = 42
os.makedirs("outputs", exist_ok=True)   # charts, model and sample file are saved here

# %%
# 2. Load the dataset
# Upload creditcard.csv to Colab (Files panel on the left) or change the path.
DATA_PATH = "creditcard.csv"
df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
df.head()

# %%
# 3. Basic checks
print("Missing values in total:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\nClass distribution:\n", df["Class"].value_counts())
print(f"\nFraud percentage: {df['Class'].mean() * 100:.3f}%")
df[["Time", "Amount"]].describe()

# %% [markdown]
# ## Exploratory Data Analysis (EDA)

# %%
# 4. Class imbalance chart
plt.figure(figsize=(5, 4))
ax = sns.countplot(x="Class", data=df, palette=["steelblue", "crimson"])
ax.set_xticklabels(["Genuine (0)", "Fraud (1)"])
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Class distribution — highly imbalanced")
plt.tight_layout(); plt.savefig("outputs/class_distribution.png"); plt.show()

# %%
# 5. Amount and time patterns: fraud vs genuine
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(x="Class", y="Amount", data=df, ax=axes[0], showfliers=False,
            palette=["steelblue", "crimson"])
axes[0].set_title("Transaction amount (outliers hidden)")
axes[0].set_xticklabels(["Genuine", "Fraud"])

hours = (df["Time"] // 3600) % 24
sns.histplot(x=hours, hue=df["Class"], bins=24, stat="density",
             common_norm=False, ax=axes[1], palette=["steelblue", "crimson"])
axes[1].set_title("Hour of transaction (approx.)"); axes[1].set_xlabel("Hour")
plt.tight_layout(); plt.savefig("outputs/amount_time.png"); plt.show()

# %%
# 6. Which PCA features separate fraud best?
corr = df.corr()["Class"].drop("Class").sort_values()
plt.figure(figsize=(10, 4))
corr.plot(kind="bar", color=["crimson" if v < 0 else "teal" for v in corr])
plt.title("Correlation of each feature with Class")
plt.tight_layout(); plt.savefig("outputs/feature_correlation.png"); plt.show()

top4 = corr.abs().sort_values(ascending=False).index[:4].tolist()
print("Most related features:", top4)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for ax, col in zip(axes, top4):
    sns.kdeplot(df.loc[df["Class"] == 0, col], ax=ax, label="Genuine", fill=True)
    sns.kdeplot(df.loc[df["Class"] == 1, col], ax=ax, label="Fraud", fill=True, color="crimson")
    ax.set_title(col); ax.legend()
plt.tight_layout(); plt.savefig("outputs/top_features.png"); plt.show()

# %% [markdown]
# ## Preprocessing

# %%
# 7. Remove duplicates and split the data (60% train / 20% validation / 20% test)
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
X, y = df[FEATURES], df["Class"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE)

for name, part in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
    print(f"{name:<11} rows: {len(part):>7,}   fraud: {part.sum():>4}")

# %%
# 8. Scaling: V1–V28 are already PCA-scaled; only Time and Amount need scaling.
# RobustScaler handles the extreme amounts well. The scaler lives inside each model
# pipeline, so it learns only from training data (no leakage) and the saved model
# accepts raw columns directly — which is what the app sends it.
def make_preprocessor():
    return ColumnTransformer(
        [("scale", RobustScaler(), ["Time", "Amount"])],
        remainder="passthrough")

# %% [markdown]
# ## Model training
# Two ways of handling imbalance are compared:
# **class weights** (fraud mistakes cost more) and **SMOTE** (synthetic fraud examples,
# applied only to the training data inside the pipeline).

# %%
# 9. Define and train the models
ratio = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000))]),
    "Random Forest": Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                         min_samples_leaf=2, n_jobs=-1,
                                         random_state=RANDOM_STATE))]),
    "XGBoost": Pipeline([
        ("prep", make_preprocessor()),
        ("model", XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                scale_pos_weight=ratio, eval_metric="aucpr",
                                tree_method="hist", n_jobs=-1,
                                random_state=RANDOM_STATE))]),
    "XGBoost + SMOTE": ImbPipeline([
        ("prep", make_preprocessor()),
        ("smote", SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)),
        ("model", XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                eval_metric="aucpr", tree_method="hist", n_jobs=-1,
                                random_state=RANDOM_STATE))]),
}

val_probs = {}
for name, model in models.items():
    print(f"Training {name} ...")
    model.fit(X_train, y_train)
    val_probs[name] = model.predict_proba(X_val)[:, 1]
print("All models trained.")

# %%
# 10. Compare models on the validation set
def scores(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {"Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred),
            "F1-score": f1_score(y_true, pred),
            "ROC-AUC": roc_auc_score(y_true, prob),
            "PR-AUC": average_precision_score(y_true, prob)}

val_results = pd.DataFrame({n: scores(y_val, p) for n, p in val_probs.items()}).T.round(4)
val_results = val_results.sort_values("PR-AUC", ascending=False)
val_results.to_csv("outputs/validation_comparison.csv")
val_results

# %%
# 11. Precision-Recall and ROC curves (validation set)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, prob in val_probs.items():
    p, r, _ = precision_recall_curve(y_val, prob)
    axes[0].plot(r, p, label=f"{name} ({val_results.loc[name, 'PR-AUC']:.3f})")
    fpr, tpr, _ = roc_curve(y_val, prob)
    axes[1].plot(fpr, tpr, label=f"{name} ({val_results.loc[name, 'ROC-AUC']:.3f})")
axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (PR-AUC)")
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (ROC-AUC)")
axes[0].legend(); axes[1].legend()
plt.tight_layout(); plt.savefig("outputs/pr_roc_curves.png"); plt.show()

# %%
# 12. Pick the best model and tune its alert threshold (on validation data only)
best_name = val_results.index[0]
best_model = models[best_name]
print("Best model by PR-AUC:", best_name)

p, r, t = precision_recall_curve(y_val, val_probs[best_name])
f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
best_threshold = float(t[np.argmax(f1)])
print(f"Best threshold (max F1 on validation): {best_threshold:.3f}")

plt.figure(figsize=(7, 4))
plt.plot(t, p[:-1], label="Precision"); plt.plot(t, r[:-1], label="Recall")
plt.plot(t, f1, label="F1-score")
plt.axvline(best_threshold, color="k", ls="--", lw=1, label=f"Chosen = {best_threshold:.2f}")
plt.xlabel("Threshold"); plt.title(f"Threshold tuning — {best_name}")
plt.legend(); plt.tight_layout(); plt.savefig("outputs/threshold_tuning.png"); plt.show()

# %% [markdown]
# ## Final evaluation on the untouched test set

# %%
# 13. Test-set results for the chosen model
test_prob = best_model.predict_proba(X_test)[:, 1]
final = pd.DataFrame({
    "Threshold 0.50": scores(y_test, test_prob, 0.5),
    f"Tuned threshold {best_threshold:.2f}": scores(y_test, test_prob, best_threshold),
}).T.round(4)
final.to_csv("outputs/test_results.csv")

y_pred = (test_prob >= best_threshold).astype(int)
print(f"===== {best_name} on TEST set (threshold {best_threshold:.2f}) =====")
print(classification_report(y_test, y_pred, digits=4, target_names=["Genuine", "Fraud"]))
final

# %%
# 14. Confusion matrix (test set)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Genuine", "Fraud"], yticklabels=["Genuine", "Fraud"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Confusion matrix — {best_name}")
plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png"); plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"Frauds caught: {tp} of {tp + fn}  |  Frauds missed: {fn}  |  False alarms: {fp}")

# %%
# 15. Feature importance (tree models)
final_step = best_model.named_steps["model"]
if hasattr(final_step, "feature_importances_"):
    names = ["Time", "Amount"] + [f for f in FEATURES if f not in ("Time", "Amount")]
    imp = pd.Series(final_step.feature_importances_, index=names).sort_values().tail(15)
    imp.plot(kind="barh", figsize=(7, 5), color="teal")
    plt.title(f"Top 15 features — {best_name}")
    plt.tight_layout(); plt.savefig("outputs/feature_importance.png"); plt.show()

# %%
# 16. Save the model and a demo file for the app
joblib.dump({"model": best_model, "features": FEATURES, "name": best_name,
             "threshold": best_threshold,
             "test_metrics": final.iloc[1].to_dict()},
            "outputs/fraud_model.pkl")

# Demo file: every fraud in the test set plus 3,000 genuine test transactions.
test_df = X_test.copy(); test_df["Class"] = y_test.values
demo = pd.concat([test_df[test_df["Class"] == 1],
                  test_df[test_df["Class"] == 0].sample(min(3000, (test_df["Class"] == 0).sum()),
                                                        random_state=RANDOM_STATE)])
demo.sample(frac=1, random_state=RANDOM_STATE).to_csv("outputs/sample_transactions.csv", index=False)

print("Saved outputs/fraud_model.pkl and outputs/sample_transactions.csv")
print("Download both files and put them next to app.py.")
