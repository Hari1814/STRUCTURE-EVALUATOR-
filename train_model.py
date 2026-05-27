"""
train_model.py
==============
Trains 3 supervised ML models on your project structure CSV.

Models:
  1. Logistic Regression
  2. Random Forest
  3. SVM (Support Vector Machine)

Improvements over baseline:
  - Feature engineering (5 new derived ratio features)
  - StandardScaler normalization (critical for LR + SVM)
  - class_weight='balanced' to fix imbalance
  - K-Fold cross-validation (5-fold stratified)
  - Full comparison report saved to training_report.txt + training_report.png

Run: python train_model.py
Install: pip install scikit-learn pandas matplotlib seaborn
"""

import pathlib
import pickle
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════
#  SETTINGS
# ══════════════════════════════════════════════════════
CSV_FILE    = "comparison_results.csv"
TEST_SIZE   = 0.2
RANDOM_SEED = 42
K_FOLDS     = 5
REPORT_FILE = "training_report.txt"

FEATURE_COLS = [
    "total_files", "total_loc", "avg_loc_per_file", "max_depth",
    "max_loc_single_file", "total_size_kb", "total_folders",
    "avg_files_per_folder", "max_files_1_folder", "large_file_count",
    "structural_density", "largest_file_ratio",
    "class_count", "function_count", "import_count",
    "ext_jsx", "ext_js", "ext_ts", "ext_tsx",
    "ext_css", "ext_scss", "ext_html", "ext_json", "ext_py",
    "folder_src", "folder_components", "folder_pages", "folder_utils",
    "folder_hooks", "folder_assets", "folder_lib", "folder_data",
    "folder_ui", "folder_tests",
]

LABEL_COL   = "label"
LABEL_ORDER = ["Underengineered", "Balanced", "Overengineered"]


def divider(char="=", width=62):
    print(char * width)

def pline(text=""):
    print(f"  {text}")


# ══════════════════════════════════════════════════════
#  STEP 1 — Load data
# ══════════════════════════════════════════════════════
def load_data():
    import pandas as pd

    if not pathlib.Path(CSV_FILE).exists():
        print(f"ERROR: {CSV_FILE} not found. Run main.py first!")
        return None, None

    df = pd.read_csv(CSV_FILE)

    divider()
    pline("STEP 1 — LOADING DATA")
    divider()
    pline(f"CSV file      : {CSV_FILE}")
    pline(f"Total rows    : {len(df)}  (projects)")
    pline(f"Total columns : {len(df.columns)}")
    print()
    pline("Label distribution:")
    counts = df[LABEL_COL].value_counts()
    for label in LABEL_ORDER:
        n = counts.get(label, 0)
        bar = "█" * n
        pline(f"  {label:<18} : {n:>3}  {bar}")
    print()

    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        pline(f"Missing features (skipped): {missing}")

    X = df[available].fillna(0)
    y = df[LABEL_COL]
    return X, y


# ══════════════════════════════════════════════════════
#  STEP 2 — Feature engineering
#  Add 5 derived ratio features that help separate labels
# ══════════════════════════════════════════════════════
def engineer_features(X):
    Xe = X.copy()

    if "function_count" in Xe and "total_files" in Xe:
        Xe["functions_per_file"] = Xe["function_count"] / (Xe["total_files"] + 1)

    if "import_count" in Xe and "total_files" in Xe:
        Xe["imports_per_file"] = Xe["import_count"] / (Xe["total_files"] + 1)

    if "max_depth" in Xe and "total_files" in Xe:
        Xe["depth_to_file_ratio"] = Xe["max_depth"] / (Xe["total_files"] + 1)

    if "max_loc_single_file" in Xe and "avg_loc_per_file" in Xe:
        Xe["loc_spike_ratio"] = Xe["max_loc_single_file"] / (Xe["avg_loc_per_file"] + 1)

    if "class_count" in Xe and "total_folders" in Xe:
        Xe["class_density"] = Xe["class_count"] / (Xe["total_folders"] + 1)

    new_feats = [c for c in Xe.columns if c not in X.columns]
    pline(f"New engineered features: {new_feats}")
    pline(f"Total features          : {len(Xe.columns)}")
    return Xe


# ══════════════════════════════════════════════════════
#  STEP 3 — Train all 3 models
# ══════════════════════════════════════════════════════
def train_all_models(X, y):
    from sklearn.linear_model    import LogisticRegression
    from sklearn.ensemble        import RandomForestClassifier
    from sklearn.svm             import SVC
    from sklearn.preprocessing   import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
    from sklearn.metrics         import accuracy_score, classification_report, confusion_matrix
    from sklearn.pipeline        import Pipeline
    import numpy as np

    divider()
    pline("STEP 3 — TRAINING 3 MODELS")
    divider()

    le = LabelEncoder()
    le.fit(LABEL_ORDER)
    y_enc = le.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=y_enc
    )

    pline(f"Train samples : {len(X_train)}")
    pline(f"Test samples  : {len(X_test)}")
    pline(f"K-Fold splits : {K_FOLDS}")
    print()

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(
                class_weight="balanced", max_iter=1000,
                random_state=RANDOM_SEED, C=0.5,
            ))
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                max_depth=8, min_samples_split=3,
                random_state=RANDOM_SEED,
            ))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(
                kernel="rbf", class_weight="balanced",
                C=1.0, gamma="scale", probability=True,
                random_state=RANDOM_SEED,
            ))
        ]),
    }

    cv      = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    results = {}

    for name, pipeline in models.items():
        divider("-")
        pline(f"MODEL: {name}")
        divider("-")

        cv_scores = cross_val_score(pipeline, X, y_enc, cv=cv, scoring="accuracy")
        pipeline.fit(X_train, y_train)
        y_pred   = pipeline.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)

        pline(f"Test Accuracy     : {test_acc*100:.1f}%")
        pline(f"CrossVal Accuracy : {cv_scores.mean()*100:.1f}% +- {cv_scores.std()*100:.1f}%")
        print()

        report = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)
        print(report)

        cm = confusion_matrix(y_test, y_pred)
        pline("Confusion Matrix:")
        pline("  " + "".join(f"{cls[:8]:>12}" for cls in le.classes_))
        for i, row_label in enumerate(le.classes_):
            pline(f"  {row_label:<18}" + "".join(f"{cm[i][j]:>12}" for j in range(len(le.classes_))))
        print()

        results[name] = {
            "pipeline" : pipeline,
            "test_acc" : test_acc,
            "cv_mean"  : cv_scores.mean(),
            "cv_std"   : cv_scores.std(),
            "cv_scores": cv_scores,
            "y_pred"   : y_pred,
            "y_test"   : y_test,
            "cm"       : cm,
            "report"   : report,
        }

    return results, le, X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════
#  STEP 4 — Pick best model & save
# ══════════════════════════════════════════════════════
def save_best_model(results, le):
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best      = results[best_name]

    divider()
    pline("STEP 4 — BEST MODEL SUMMARY")
    divider()
    for name, r in results.items():
        marker = "  <-- BEST" if name == best_name else ""
        pline(f"  {name:<22}: test={r['test_acc']*100:.1f}%  cv={r['cv_mean']*100:.1f}%{marker}")
    print()
    pline(f"Best model : {best_name}")
    pline(f"CrossVal   : {best['cv_mean']*100:.1f}% +- {best['cv_std']*100:.1f}%")
    pline(f"Test Acc   : {best['test_acc']*100:.1f}%")
    print()

    with open("best_model.pkl", "wb") as f:
        pickle.dump({"model": best["pipeline"], "label_encoder": le, "name": best_name}, f)
    pline("Best model saved -> best_model.pkl")
    return best_name, best


# ══════════════════════════════════════════════════════
#  STEP 5 — Feature importance (Random Forest)
# ══════════════════════════════════════════════════════
def show_feature_importance(results, X):
    if "RandomForest" not in results:
        return []
    rf_clf      = results["RandomForest"]["pipeline"].named_steps["clf"]
    importances = rf_clf.feature_importances_
    feat_imp    = sorted(zip(X.columns, importances), key=lambda x: -x[1])

    divider()
    pline("STEP 5 — FEATURE IMPORTANCE  (Random Forest — top 15)")
    divider()
    for name, imp in feat_imp[:15]:
        bar = "█" * int(imp * 60)
        pline(f"  {name:<30}: {imp:.4f}  {bar}")
    print()
    return feat_imp


# ══════════════════════════════════════════════════════
#  STEP 6 — Generate 6-panel training graph
# ══════════════════════════════════════════════════════
def generate_graphs(results, le, X, y, feat_imp):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import seaborn as sns
        import numpy as np
        from sklearn.metrics import f1_score
    except ImportError:
        pline("Graphs skipped — pip install matplotlib seaborn")
        return

    label_colors = {"Underengineered": "#f5a623", "Balanced": "#4caf50", "Overengineered": "#e74c3c"}
    model_colors = {"LogisticRegression": "#3498db", "RandomForest": "#2ecc71", "SVM": "#e74c3c"}
    model_names  = list(results.keys())

    fig = plt.figure(figsize=(22, 14))
    fig.suptitle(
        "ML Model Training Report — Project Structure Classifier\n"
        "Logistic Regression  |  Random Forest  |  SVM",
        fontsize=15, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Graph 1: Test vs CrossVal accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    x   = np.arange(len(model_names))
    w   = 0.35
    ax1.bar(x - w/2, [results[m]["test_acc"]*100   for m in model_names], w,
            label="Test Acc", color=[model_colors[m] for m in model_names], alpha=0.85)
    ax1.bar(x + w/2, [results[m]["cv_mean"]*100     for m in model_names], w,
            label="CrossVal", color=[model_colors[m] for m in model_names], alpha=0.45,
            yerr=[results[m]["cv_std"]*100 for m in model_names], capsize=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["LogReg", "RndForest", "SVM"], fontsize=9)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Test vs Cross-Validation Accuracy")
    ax1.set_ylim(0, 100)
    ax1.legend(fontsize=8)
    ax1.axhline(y=70, color="red", linestyle="--", alpha=0.4, linewidth=1)
    ax1.text(2.5, 71, "70% target", fontsize=7, color="red", alpha=0.6)

    # Graph 2: Confusion matrix — best model
    ax2    = fig.add_subplot(gs[0, 1])
    best_n = max(results, key=lambda k: results[k]["cv_mean"])
    sns.heatmap(results[best_n]["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=ax2, linewidths=0.5, annot_kws={"size": 11})
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    ax2.set_title(f"Confusion Matrix — {best_n} (Best)")
    ax2.tick_params(axis="x", rotation=15, labelsize=8)
    ax2.tick_params(axis="y", rotation=0,  labelsize=8)

    # Graph 3: Feature importance
    ax3 = fig.add_subplot(gs[0, 2])
    if feat_imp:
        top  = feat_imp[:12]
        nms, vls = zip(*top)
        clrs = ["#e74c3c" if v > 0.10 else "#3498db" if v > 0.04 else "#95a5a6" for v in vls]
        ax3.barh(list(reversed(nms)), list(reversed(vls)), color=list(reversed(clrs)))
        ax3.set_xlabel("Importance Score")
        ax3.set_title("Feature Importance (Random Forest)")
        ax3.tick_params(axis="y", labelsize=7)

    # Graph 4: Per-class F1 score comparison
    ax4 = fig.add_subplot(gs[1, 0])
    x   = np.arange(len(le.classes_))
    w   = 0.25
    for i, (mname, r) in enumerate(results.items()):
        f1s = f1_score(r["y_test"], r["y_pred"], average=None,
                       labels=list(range(len(le.classes_))), zero_division=0)
        ax4.bar(x + (i-1)*w, f1s*100, w, label=mname, color=model_colors[mname], alpha=0.85)
    ax4.set_xticks(x)
    ax4.set_xticklabels(["Under", "Balanced", "Over"], fontsize=9)
    ax4.set_ylabel("F1 Score (%)")
    ax4.set_title("Per-Class F1 Score — All 3 Models")
    ax4.set_ylim(0, 100)
    ax4.legend(fontsize=7)

    # Graph 5: CrossVal score distribution (box plot)
    ax5 = fig.add_subplot(gs[1, 1])
    bp  = ax5.boxplot([results[m]["cv_scores"]*100 for m in model_names],
                      labels=["LogReg", "RndForest", "SVM"],
                      patch_artist=True, notch=False)
    for patch, mname in zip(bp["boxes"], model_names):
        patch.set_facecolor(model_colors[mname])
        patch.set_alpha(0.7)
    ax5.set_ylabel("Accuracy (%)")
    ax5.set_title(f"{K_FOLDS}-Fold Cross-Validation Distribution")
    ax5.axhline(y=70, color="red", linestyle="--", alpha=0.4, linewidth=1)

    # Graph 6: Label distribution
    ax6    = fig.add_subplot(gs[1, 2])
    counts = y.value_counts()
    vals   = [counts.get(l, 0) for l in LABEL_ORDER]
    bars   = ax6.bar(LABEL_ORDER, vals,
                     color=[label_colors[l] for l in LABEL_ORDER], edgecolor="white")
    ax6.set_ylabel("Number of Projects")
    ax6.set_title("Dataset Label Distribution")
    ax6.tick_params(axis="x", rotation=10)
    for bar, val in zip(bars, vals):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(val), ha="center", fontweight="bold", fontsize=11)

    plt.savefig("training_report.png", dpi=150, bbox_inches="tight")
    pline("Training graphs saved -> training_report.png")
    plt.show()


# ══════════════════════════════════════════════════════
#  STEP 7 — Save text report for team lead
# ══════════════════════════════════════════════════════
def save_text_report(results, le, feat_imp, X):
    lines = []
    lines.append("=" * 65)
    lines.append("  ML MODEL EVALUATION REPORT")
    lines.append("  Project Structure Classifier — 3 Model Comparison")
    lines.append("=" * 65)
    lines.append(f"  Models   : LogisticRegression | RandomForest | SVM")
    lines.append(f"  Labels   : Underengineered / Balanced / Overengineered")
    lines.append(f"  Features : {len(X.columns)}")
    lines.append(f"  CV       : {K_FOLDS}-Fold Stratified")
    lines.append("")

    lines.append("=" * 65)
    lines.append("  ACCURACY SUMMARY")
    lines.append("=" * 65)
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    for name, r in results.items():
        marker = "  <-- BEST" if name == best_name else ""
        lines.append(f"  {name:<22}: test={r['test_acc']*100:.1f}%  "
                     f"cv={r['cv_mean']*100:.1f}% +- {r['cv_std']*100:.1f}%{marker}")
    lines.append("")

    for name, r in results.items():
        lines.append("=" * 65)
        lines.append(f"  {name}")
        lines.append("=" * 65)
        lines.append(f"  Test Accuracy : {r['test_acc']*100:.1f}%")
        lines.append(f"  CrossVal      : {r['cv_mean']*100:.1f}% +- {r['cv_std']*100:.1f}%")
        lines.append(f"  CV Scores     : {[round(s*100,1) for s in r['cv_scores']]}")
        lines.append("")
        lines.append("  Classification Report:")
        for line in r["report"].split("\n"):
            lines.append(f"    {line}")
        lines.append("")

    if feat_imp:
        lines.append("=" * 65)
        lines.append("  TOP 10 FEATURES  (Random Forest)")
        lines.append("=" * 65)
        for fname, imp in feat_imp[:10]:
            bar = "█" * int(imp * 50)
            lines.append(f"  {fname:<30}: {imp:.4f}  {bar}")
        lines.append("")

    best_r = results[best_name]
    lines.append("=" * 65)
    lines.append("  VERDICT & NEXT STEPS")
    lines.append("=" * 65)
    lines.append(f"  Best model : {best_name}")
    lines.append(f"  CrossVal   : {best_r['cv_mean']*100:.1f}%")
    if best_r["cv_mean"] < 0.70:
        lines.append("  Status     : Needs improvement (target > 70%)")
        lines.append("  Actions    :")
        lines.append("    1. Add more training projects (aim for 200+)")
        lines.append("    2. Verify cloned repos contain .py/.js source files")
        lines.append("    3. Review label assignment thresholds in main.py")
        lines.append("    4. Consider tuning hyperparameters (C, n_estimators)")
    else:
        lines.append("  Status     : Good — ready for predictions!")
        lines.append("  Next step  : Run predict_project.py on new folders")
    lines.append("")
    lines.append("  Output files:")
    lines.append("    best_model.pkl       — saved trained model for predictions")
    lines.append("    training_report.png  — graphs for team presentation")
    lines.append("    training_report.txt  — this report")

    report_text = "\n".join(lines)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)

    print()
    divider()
    pline(f"Text report saved -> {REPORT_FILE}")
    divider()
    print()
    print(report_text)


# ══════════════════════════════════════════════════════
#  STEP 8 — Demo prediction
# ══════════════════════════════════════════════════════
def predict_demo(results, le, X):
    import pandas as pd

    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    pipeline  = results[best_name]["pipeline"]

    divider()
    pline(f"STEP 8 — DEMO PREDICTION  (using {best_name})")
    divider()

    demo = {
        "total_files": 18, "total_loc": 900, "avg_loc_per_file": 50,
        "max_depth": 3, "max_loc_single_file": 150, "total_size_kb": 120,
        "total_folders": 6, "avg_files_per_folder": 3, "max_files_1_folder": 8,
        "large_file_count": 0, "structural_density": 3.0, "largest_file_ratio": 0.17,
        "class_count": 4, "function_count": 22, "import_count": 18,
        "ext_jsx": 8, "ext_js": 3, "ext_ts": 0, "ext_tsx": 0,
        "ext_css": 2, "ext_scss": 0, "ext_html": 1, "ext_json": 1, "ext_py": 0,
        "folder_src": 1, "folder_components": 1, "folder_pages": 1,
        "folder_utils": 1, "folder_hooks": 0, "folder_assets": 1,
        "folder_lib": 0, "folder_data": 0, "folder_ui": 0, "folder_tests": 0,
        "functions_per_file": 22/19, "imports_per_file": 18/19,
        "depth_to_file_ratio": 3/19, "loc_spike_ratio": 150/51, "class_density": 4/7,
    }

    input_df = pd.DataFrame([{c: demo.get(c, 0) for c in X.columns}])
    pred_enc = pipeline.predict(input_df)[0]
    pred_lbl = le.inverse_transform([pred_enc])[0]
    probs    = pipeline.predict_proba(input_df)[0]
    emoji    = {"Balanced": "GREEN", "Underengineered": "YELLOW", "Overengineered": "RED"}.get(pred_lbl, "?")

    pline(f"Demo project : 18 files, depth=3, avg_loc=50, 22 functions")
    pline(f"Prediction   : [{emoji}]  {pred_lbl}")
    print()
    pline("Confidence scores:")
    for cls, prob in zip(le.classes_, probs):
        bar = "█" * int(prob * 35)
        pline(f"  {cls:<18} : {prob*100:5.1f}%  {bar}")
    print()


# ══════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════
def main():
    try:
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        print("Install: pip install scikit-learn pandas matplotlib seaborn")
        return

    divider()
    pline("ML MODEL TRAINER — 3 MODEL COMPARISON")
    pline("LogisticRegression  |  RandomForest  |  SVM")
    divider()
    print()

    X, y = load_data()
    if X is None:
        return

    divider()
    pline("STEP 2 — FEATURE ENGINEERING")
    divider()
    X = engineer_features(X)
    print()

    results, le, X_train, X_test, y_train, y_test = train_all_models(X, y)
    best_name, best = save_best_model(results, le)
    feat_imp = show_feature_importance(results, X)

    divider()
    pline("STEP 6 — GENERATING GRAPHS")
    divider()
    generate_graphs(results, le, X, y, feat_imp)

    save_text_report(results, le, feat_imp, X)
    predict_demo(results, le, X)

    divider()
    pline("ALL DONE!")
    pline("  best_model.pkl       -> use this to predict new projects")
    pline("  training_report.png  -> graphs for team presentation")
    pline("  training_report.txt  -> full report for team lead")
    divider()


if __name__ == "__main__":
    main()
