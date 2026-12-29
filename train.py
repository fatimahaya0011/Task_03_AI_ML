import pickle
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, make_column_selector as cols
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from features import add_features

SEED = 42

# 1. Load, remove duplicates (ID removed first, or no two rows would ever match)
df = pd.read_csv("data/telco.csv")
rows_before = len(df)
df = df.drop(columns="customerID").drop_duplicates()
print(f"Rows: {rows_before} -> {len(df)} after removing duplicates")
df = add_features(df)
print("Missing values left:", int(df.isna().sum().sum()))
X, y = df.drop(columns="Churn"), (df["Churn"] == "Yes").astype(int)
print(f"Churn rate: {y.mean():.3f}")

# 2. Split BEFORE learning anything, so the test set stays unseen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

sns.countplot(x=df["Churn"]); plt.title("Churn count"); plt.tight_layout()
plt.savefig("class_balance.png"); plt.close()

# 3. Preparation lives inside the pipeline, so each CV fold learns it from its own training part
prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), cols(dtype_include="number")),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
     cols(dtype_exclude="number")),
])

models = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"model__max_depth": [4, 6, 8], "model__min_samples_leaf": [10, 50]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED),
                      {"model__max_depth": [6, 10], "model__min_samples_leaf": [5, 20]}),
    "SVM": (SVC(random_state=SEED),
            {"model__C": [0.1, 1], "model__kernel": ["linear", "rbf"]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
                          {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1],
                           "model__max_depth": [2, 3]}),
}

# 4. Tune with 5-fold cross validation on training data only
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
base = cross_val_score(Pipeline([("prep", prep), ("model", DummyClassifier())]),
                       X_train, y_train, cv=cv, scoring="roc_auc").mean()
print(f"Baseline (guess only) CV ROC-AUC: {base:.3f}")
searches = {}
for name, (model, grid) in models.items():
    pipe = Pipeline([("prep", prep), ("select", SelectKBest(f_classif)), ("model", model)])
    searches[name] = GridSearchCV(pipe, {"select__k": [20, "all"], **grid},
                                  cv=cv, scoring="roc_auc").fit(X_train, y_train)
    s = searches[name]
    std = s.cv_results_["std_test_score"][s.best_index_]
    print(f"{name}: CV ROC-AUC {s.best_score_:.4f} +/- {std:.4f} {s.best_params_}")

# 5. Pick the winner using CV only (never the test set)
best_name = max(searches, key=lambda n: searches[n].best_score_)
best = searches[best_name].best_estimator_

# 6. Each model gets its own cut-off, chosen on training data to balance precision and recall
rows, cutoffs = [], {}
for name, s in searches.items():
    est = s.best_estimator_
    method = "decision_function" if name == "SVM" else "predict_proba"
    def score(out):
        return out if out.ndim == 1 else out[:, 1]
    oof = score(cross_val_predict(est, X_train, y_train, cv=cv, method=method))
    grid = pd.Series(oof).quantile([i / 100 for i in range(5, 96)]).values
    cut = max(grid, key=lambda t: f1_score(y_train, oof >= t))
    cutoffs[name] = float(cut)
    test_score = score(getattr(est, method)(X_test))
    pred = test_score >= cut
    rows.append({"Model": name, "CV ROC-AUC": s.best_score_,
                 "Test ROC-AUC": roc_auc_score(y_test, test_score),
                 "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred)})
    if name == best_name:
        ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Stay", "Leave"])
        plt.title(name); plt.tight_layout(); plt.savefig("confusion_matrix.png"); plt.close()

results = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False)
results.to_csv("results.csv", index=False)
print(results.round(3).to_string(index=False))
print("Best:", best_name, "cut-off:", round(cutoffs[best_name], 3))
print("Always 'stays' accuracy:", round(1 - y_test.mean(), 3))

# 7. Feature importance: shuffle one column and see how much the score drops
imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED)
imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(10)
print(imp.round(4).to_string())
sns.barplot(x=imp.values, y=imp.index); plt.title("Top 10 features"); plt.ylabel(""); plt.tight_layout()
plt.savefig("feature_importance.png"); plt.close()

# 8. Save the whole pipeline (preparation + model) with the cut-off
bundle = {"model": best, "name": best_name, "cutoff": cutoffs[best_name]}
joblib.dump(bundle, "churn_model.joblib")
with open("churn_model.pkl", "wb") as f:
    pickle.dump(bundle, f)
