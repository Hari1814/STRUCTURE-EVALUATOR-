"""
scoring_system.py
=================
Gives every project a 0-100 score across 5 dimensions:

  1. Structure Score     — how well-organised the folders are
  2. Complexity Score    — are files the right size?
  3. Modularity Score    — is code properly broken into functions/classes?
  4. Separation Score    — are concerns separated into the right folders?
  5. Consistency Score   — is the project consistent throughout?

Final score = weighted average of all 5 → overall 0-100

  0  - 40  : Underengineered (too simple/flat)
  41 - 70  : Needs improvement
  71 - 85  : Balanced (healthy)
  86 - 100 : Overengineered (too complex)

USAGE:
  python scoring_system.py                       <- prompts for path
  python scoring_system.py my-project            <- direct folder
  python scoring_system.py "C:/path/to/project"  <- full path

REQUIRES: best_model.pkl (from train_model.py)
Install:  pip install scikit-learn pandas
"""

import sys
import pathlib
import pickle
import os
from collections import Counter


# ══════════════════════════════════════════════════════
#  SETTINGS — keep in sync with main.py
# ══════════════════════════════════════════════════════
EXCLUDE_FOLDERS = {"node_modules", "dist", "build", ".git", "__pycache__"}
EXCLUDE_FILES   = {"package-lock.json", "package.json", "vite.svg", "react.svg"}
LARGE_FILE_LOC  = 300
MAX_DEPTH       = 10

TRACKED_EXTENSIONS = [
    ".jsx", ".js", ".ts", ".tsx",
    ".css", ".scss", ".html",
    ".md", ".json", ".py"
]
TRACKED_FOLDERS = [
    "src", "components", "pages", "utils",
    "hooks", "assets", "lib", "data", "ui", "tests"
]

# Ideal healthy ranges used to compute scores
IDEAL = {
    "total_files"       : (8,  35),    # healthy file count range
    "avg_loc_per_file"  : (40, 200),   # healthy avg lines per file
    "max_depth"         : (2,  5),     # healthy folder depth
    "structural_density": (2,  12),    # healthy files-per-folder ratio
    "largest_file_ratio": (0,  0.4),   # healthy largest-file dominance
    "functions_per_file": (1,  8),     # healthy functions per file
    "class_density"     : (0,  3),     # healthy classes per folder
}


# ══════════════════════════════════════════════════════
#  SCAN — same logic as main.py / predict_project.py
# ══════════════════════════════════════════════════════
def count_lines(filepath):
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


def scan_project(root_path):
    root = pathlib.Path(root_path).resolve()
    if not root.exists() or not root.is_dir():
        print(f"\n  ERROR: '{root_path}' not found or not a folder.")
        return None

    print(f"\n  Scanning: {root.name}")

    total_files = total_loc = total_size_bytes = 0
    largest_file = ("", 0)
    all_loc_values = []
    folder_depths = []
    ext_counter = Counter()
    folders_found = set()
    large_file_count = 0
    files_per_folder = []
    max_files_1_folder = 0
    class_count = function_count = import_count = 0

    text_ext = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp",
        ".h", ".cs", ".go", ".rb", ".php", ".html", ".css", ".scss",
        ".json", ".xml", ".yaml", ".yml", ".md", ".txt", ".sh", ".sql"
    }

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith((".", "__")) and d not in EXCLUDE_FOLDERS
        ]
        current = pathlib.Path(dirpath)
        folders_found.add(current.name.lower())

        try:
            depth = len(current.relative_to(root).parts)
        except ValueError:
            depth = 0

        if depth > MAX_DEPTH:
            continue

        folder_depths.append(depth)
        folder_file_count = 0

        for filename in filenames:
            if filename.startswith(".") or filename in EXCLUDE_FILES:
                continue
            filepath = current / filename
            folder_file_count += 1
            total_files += 1

            try:
                size = filepath.stat().st_size
            except Exception:
                size = 0

            total_size_bytes += size
            ext = filepath.suffix.lower()
            ext_counter[ext] += 1

            loc = 0
            if ext in text_ext:
                loc = count_lines(filepath)
                if ext in {".py", ".js", ".ts", ".jsx", ".tsx"}:
                    try:
                        raw = filepath.read_text(encoding="utf-8", errors="ignore")
                        if ext == ".py":
                            class_count    += raw.count("\nclass ")
                            function_count += raw.count("\ndef ")
                            import_count   += raw.count("\nimport ") + raw.count("\nfrom ")
                        else:
                            class_count    += raw.count("\nclass ")
                            function_count += (raw.count("\nfunction ") +
                                               raw.count("\n  function ") +
                                               raw.count("=> {") + raw.count("=>{"))
                            import_count   += raw.count("\nimport ")
                    except Exception:
                        pass

            total_loc += loc
            if loc > 0:
                all_loc_values.append(loc)
            if loc > LARGE_FILE_LOC:
                large_file_count += 1
            if size > largest_file[1]:
                largest_file = (filepath, size)

        files_per_folder.append(folder_file_count)
        if folder_file_count > max_files_1_folder:
            max_files_1_folder = folder_file_count

    if not folder_depths:
        print("  ERROR: No files found.")
        return None

    max_depth            = max(folder_depths)
    avg_loc              = total_loc // total_files if total_files > 0 else 0
    max_loc_single       = max(all_loc_values) if all_loc_values else 0
    avg_files_per_folder = sum(files_per_folder) // len(files_per_folder) if files_per_folder else 0
    total_folders        = len(folder_depths)
    structural_density   = round(total_files / total_folders if total_folders > 0 else 0, 2)
    largest_file_ratio   = round(max_loc_single / total_loc if total_loc > 0 else 0, 2)
    functions_per_file   = round(function_count / total_files if total_files > 0 else 0, 2)
    class_density        = round(class_count / total_folders if total_folders > 0 else 0, 2)

    return {
        "project_name"        : root.name,
        "total_files"         : total_files,
        "total_loc"           : total_loc,
        "avg_loc_per_file"    : avg_loc,
        "max_depth"           : max_depth,
        "max_loc_single_file" : max_loc_single,
        "total_size_kb"       : round(total_size_bytes / 1024, 1),
        "total_folders"       : total_folders,
        "avg_files_per_folder": avg_files_per_folder,
        "max_files_1_folder"  : max_files_1_folder,
        "large_file_count"    : large_file_count,
        "structural_density"  : structural_density,
        "largest_file_ratio"  : largest_file_ratio,
        "class_count"         : class_count,
        "function_count"      : function_count,
        "import_count"        : import_count,
        "functions_per_file"  : functions_per_file,
        "class_density"       : class_density,
        "folders_found"       : sorted(folders_found),
        "ext_counts"          : dict(ext_counter),
    }


# ══════════════════════════════════════════════════════
#  CORE: Score a single metric against its ideal range
#  Returns 0-100. Peak = 100 when value is inside range.
#  Drops off smoothly outside the range.
# ══════════════════════════════════════════════════════
def score_metric(value, low, high, invert=False):
    """
    Returns 0-100.
    - If value is between low and high → 100 (perfect)
    - Drops proportionally outside those bounds
    - invert=True means LOWER is better (e.g. largest_file_ratio)
    """
    if invert:
        # For inverted metrics, remap so low=good, high=bad
        if value <= low:
            return 100
        elif value >= high:
            return 0
        else:
            return round(100 * (1 - (value - low) / (high - low)))
    else:
        if low <= value <= high:
            return 100
        elif value < low:
            # below range — penalise proportionally
            gap = low - value
            return max(0, round(100 - (gap / low) * 100)) if low > 0 else 50
        else:
            # above range — penalise proportionally
            gap = value - high
            return max(0, round(100 - (gap / high) * 100)) if high > 0 else 0


# ══════════════════════════════════════════════════════
#  COMPUTE ALL 5 DIMENSION SCORES
# ══════════════════════════════════════════════════════
def compute_scores(m):
    tf  = m["total_files"]
    avg = m["avg_loc_per_file"]
    dep = m["max_depth"]
    sd  = m["structural_density"]
    lfr = m["largest_file_ratio"]
    fpf = m["functions_per_file"]
    cd  = m["class_density"]
    fc  = m["function_count"]
    ic  = m["import_count"]
    lfc = m["large_file_count"]
    tfo = m["total_folders"]
    ff  = m["folders_found"]

    # ── 1. STRUCTURE SCORE (how well-organised folders are) ──
    # Checks: right number of files, right depth, right density
    s_files   = score_metric(tf,  *IDEAL["total_files"])
    s_depth   = score_metric(dep, *IDEAL["max_depth"])
    s_density = score_metric(sd,  *IDEAL["structural_density"])
    # Bonus: having standard folders (src, components etc.)
    known_folders = [f for f in TRACKED_FOLDERS if f in ff]
    folder_bonus  = min(30, len(known_folders) * 6)
    structure_raw = (s_files * 0.35 + s_depth * 0.35 + s_density * 0.30)
    structure_score = min(100, round(structure_raw * 0.85 + folder_bonus * 0.15))

    # ── 2. COMPLEXITY SCORE (are files the right size?) ──
    # Checks: avg LOC per file, largest file dominance, large file count
    s_avg_loc = score_metric(avg, *IDEAL["avg_loc_per_file"])
    s_lfr     = score_metric(lfr, *IDEAL["largest_file_ratio"], invert=True)
    # Penalise for too many large files
    lfc_penalty = min(30, lfc * 6)
    complexity_score = max(0, round(
        s_avg_loc * 0.55 + s_lfr * 0.45 - lfc_penalty
    ))

    # ── 3. MODULARITY SCORE (code properly broken into functions/classes?) ──
    # Checks: functions per file, class density, import count
    s_fpf = score_metric(fpf, *IDEAL["functions_per_file"])
    s_cd  = score_metric(cd,  *IDEAL["class_density"], invert=False)
    # Import count is a proxy for how well modules communicate
    ic_per_file = ic / tf if tf > 0 else 0
    s_ic  = score_metric(ic_per_file, 0.5, 4.0)
    modularity_score = round(s_fpf * 0.50 + s_cd * 0.25 + s_ic * 0.25)

    # ── 4. SEPARATION SCORE (right folders for right concerns?) ──
    # Checks: does project have src, components, utils, pages etc.
    separation_checks = {
        "src"        : 15,   # code lives in src/
        "components" : 15,   # UI components separated
        "utils"      : 12,   # utility functions separated
        "pages"      : 10,   # pages/routes separated
        "hooks"      : 8,    # custom hooks separated (React)
        "tests"      : 10,   # tests exist
        "assets"     : 8,    # static assets separated
        "lib"        : 7,    # library code separated
        "data"       : 8,    # data/constants separated
        "ui"         : 7,    # UI primitives separated
    }
    sep_points = sum(pts for folder, pts in separation_checks.items() if folder in ff)
    max_points = sum(separation_checks.values())
    separation_score = round((sep_points / max_points) * 100)

    # ── 5. CONSISTENCY SCORE (is the project uniform?) ──
    # Checks: not too many different file types, files per folder is even
    unique_exts   = len(m["ext_counts"])
    ext_penalty   = max(0, (unique_exts - 6) * 4)   # penalise if too many types
    # std dev proxy: how uneven are folders?
    fpf_vals      = [v for v in [m["avg_files_per_folder"], m["max_files_1_folder"]] if v > 0]
    spread        = abs(fpf_vals[1] - fpf_vals[0]) if len(fpf_vals) == 2 else 0
    spread_penalty = min(25, spread * 2)
    consistency_score = max(0, round(85 - ext_penalty - spread_penalty))

    # ── OVERALL WEIGHTED SCORE ──
    overall = round(
        structure_score   * 0.30 +
        complexity_score  * 0.25 +
        modularity_score  * 0.20 +
        separation_score  * 0.15 +
        consistency_score * 0.10
    )

    return {
        "structure"   : structure_score,
        "complexity"  : complexity_score,
        "modularity"  : modularity_score,
        "separation"  : separation_score,
        "consistency" : consistency_score,
        "overall"     : overall,
        # sub-scores for explanation
        "_s_files"    : s_files,
        "_s_depth"    : s_depth,
        "_s_density"  : s_density,
        "_s_avg_loc"  : s_avg_loc,
        "_s_lfr"      : s_lfr,
        "_s_fpf"      : s_fpf,
        "_sep_pts"    : sep_points,
        "_sep_max"    : max_points,
        "_known_fols" : known_folders,
    }


# ══════════════════════════════════════════════════════
#  DETERMINE VERDICT FROM SCORE
# ══════════════════════════════════════════════════════
def score_to_verdict(overall):
    if overall <= 40:
        return "Underengineered", "Too simple — needs more structure and separation"
    elif overall <= 60:
        return "Needs Work", "Below healthy — some areas need attention"
    elif overall <= 85:
        return "Balanced", "Healthy, well-structured project"
    else:
        return "Overengineered", "Too complex — consider simplifying"


# ══════════════════════════════════════════════════════
#  LOAD ML MODEL — adds confidence on top of score
# ══════════════════════════════════════════════════════
def load_model():
    model_file = pathlib.Path("best_model.pkl")
    if not model_file.exists():
        return None, None, None
    with open(model_file, "rb") as f:
        saved = pickle.load(f)
    return saved["model"], saved["label_encoder"], saved.get("name", "model")


def get_ml_prediction(m, pipeline, le):
    try:
        import pandas as pd
        tf = m["total_files"] + 1
        row = {
            "total_files"         : m["total_files"],
            "total_loc"           : m["total_loc"],
            "avg_loc_per_file"    : m["avg_loc_per_file"],
            "max_depth"           : m["max_depth"],
            "max_loc_single_file" : m["max_loc_single_file"],
            "total_size_kb"       : m["total_size_kb"],
            "total_folders"       : m["total_folders"],
            "avg_files_per_folder": m["avg_files_per_folder"],
            "max_files_1_folder"  : m["max_files_1_folder"],
            "large_file_count"    : m["large_file_count"],
            "structural_density"  : m["structural_density"],
            "largest_file_ratio"  : m["largest_file_ratio"],
            "class_count"         : m["class_count"],
            "function_count"      : m["function_count"],
            "import_count"        : m["import_count"],
            "functions_per_file"  : m["function_count"] / tf,
            "imports_per_file"    : m["import_count"] / tf,
            "depth_to_file_ratio" : m["max_depth"] / tf,
            "loc_spike_ratio"     : m["max_loc_single_file"] / (m["avg_loc_per_file"] + 1),
            "class_density"       : m["class_count"] / (m["total_folders"] + 1),
        }
        for ext in TRACKED_EXTENSIONS:
            row[f"ext_{ext[1:]}"] = m["ext_counts"].get(ext, 0)
        for f in TRACKED_FOLDERS:
            row[f"folder_{f}"] = 1 if f in m["folders_found"] else 0

        X = pd.DataFrame([row])
        model_features = pipeline.named_steps["scaler"].feature_names_in_ \
            if hasattr(pipeline.named_steps["scaler"], "feature_names_in_") else X.columns
        for col in model_features:
            if col not in X.columns:
                X[col] = 0
        X = X[model_features]

        pred_enc = pipeline.predict(X)[0]
        pred_lbl = le.inverse_transform([pred_enc])[0]
        probs    = pipeline.predict_proba(X)[0]
        return pred_lbl, probs, list(le.classes_)
    except Exception:
        return None, None, None


# ══════════════════════════════════════════════════════
#  GENERATE DIMENSION-BY-DIMENSION TIPS
# ══════════════════════════════════════════════════════
def generate_tips(m, scores):
    tips = {}

    # Structure tips
    if scores["structure"] < 60:
        if m["total_files"] <= 5:
            tips["structure"] = f"Only {m['total_files']} files — split logic into more focused files."
        elif m["max_depth"] <= 1:
            tips["structure"] = "All files are flat in one folder — add subfolders like src/, utils/."
        elif m["structural_density"] > 12:
            tips["structure"] = f"Too many files per folder ({m['structural_density']:.1f}) — spread into subfolders."
        else:
            tips["structure"] = "Folder organisation could be improved."
    elif scores["structure"] >= 85:
        tips["structure"] = "Structure looks good — no changes needed."
    else:
        tips["structure"] = "Structure is healthy."

    # Complexity tips
    if scores["complexity"] < 60:
        if m["avg_loc_per_file"] > 200:
            tips["complexity"] = f"Avg {m['avg_loc_per_file']} lines/file is high — split large files."
        elif m["avg_loc_per_file"] < 20:
            tips["complexity"] = f"Avg only {m['avg_loc_per_file']} lines/file — files may be too granular."
        elif m["large_file_count"] > 3:
            tips["complexity"] = f"{m['large_file_count']} files over 300 lines — refactor the biggest ones."
        elif m["largest_file_ratio"] > 0.5:
            tips["complexity"] = f"{round(m['largest_file_ratio']*100)}% of code is in one file — spread it out."
        else:
            tips["complexity"] = "File sizes need attention."
    elif scores["complexity"] >= 85:
        tips["complexity"] = "File sizes are well balanced."
    else:
        tips["complexity"] = "Complexity is at a healthy level."

    # Modularity tips
    if scores["modularity"] < 60:
        if m["functions_per_file"] < 1:
            tips["modularity"] = "Very few functions detected — break logic into named functions."
        elif m["functions_per_file"] > 8:
            tips["modularity"] = f"{m['functions_per_file']:.1f} functions/file is high — split into modules."
        elif m["import_count"] < 3:
            tips["modularity"] = "Almost no imports — modules may not be communicating properly."
        else:
            tips["modularity"] = "Consider breaking code into smaller reusable pieces."
    elif scores["modularity"] >= 85:
        tips["modularity"] = "Code is well modularised."
    else:
        tips["modularity"] = "Modularity is reasonable."

    # Separation tips
    missing = [f for f in ["src", "components", "utils", "tests"] if f not in m["folders_found"]]
    if scores["separation"] < 50:
        if missing:
            tips["separation"] = f"Missing key folders: {', '.join(missing)} — add these for better separation."
        else:
            tips["separation"] = "Concerns are not well separated — group related code into named folders."
    elif scores["separation"] >= 80:
        tips["separation"] = "Concerns are well separated across folders."
    else:
        tips["separation"] = f"Good separation. Consider also adding: {', '.join(missing[:2])}." if missing else "Separation is good."

    # Consistency tips
    if scores["consistency"] < 60:
        unique = len(m["ext_counts"])
        if unique > 8:
            tips["consistency"] = f"{unique} different file types — a lot of variety. Consider standardising."
        else:
            tips["consistency"] = "File distribution across folders is uneven."
    else:
        tips["consistency"] = "Project looks consistent throughout."

    return tips


# ══════════════════════════════════════════════════════
#  PRINT THE FULL SCORE REPORT
# ══════════════════════════════════════════════════════
def print_score_report(m, scores, verdict, verdict_desc, ml_label, ml_probs, ml_classes, tips):
    W = 64

    def bar(score, width=30):
        filled = round(score / 100 * width)
        empty  = width - filled
        if score >= 71:
            fill_char = "#"
        elif score >= 41:
            fill_char = "+"
        else:
            fill_char = "-"
        return f"[{fill_char * filled}{'.' * empty}]"

    def grade(score):
        if score >= 86: return "A"
        if score >= 71: return "B"
        if score >= 56: return "C"
        if score >= 41: return "D"
        return "F"

    print()
    print("=" * W)
    print(f"  PROJECT SCORE REPORT — {m['project_name']}")
    print("=" * W)
    print()

    # Overall score — big display
    overall = scores["overall"]
    print(f"  OVERALL SCORE :  {overall} / 100    Grade: {grade(overall)}")
    print(f"  {bar(overall, 40)}")
    print(f"  Verdict       :  {verdict}")
    print(f"  Summary       :  {verdict_desc}")

    # ML model agreement
    if ml_label:
        agree = "agrees" if ml_label == verdict or (
            ml_label == "Balanced" and verdict in ("Balanced", "Needs Work")
        ) else "disagrees"
        conf  = round(max(ml_probs) * 100, 1)
        print(f"  ML model      :  {ml_label} ({conf}% confidence) — {agree} with score")

    print()
    print("-" * W)
    print("  DIMENSION BREAKDOWN")
    print("-" * W)
    print()

    dims = [
        ("1. Structure",    "structure",   "Folder organisation and depth"),
        ("2. Complexity",   "complexity",  "File sizes and code spread"),
        ("3. Modularity",   "modularity",  "Functions, classes, imports"),
        ("4. Separation",   "separation",  "Concerns in right folders"),
        ("5. Consistency",  "consistency", "Uniformity across project"),
    ]

    weights = [0.30, 0.25, 0.20, 0.15, 0.10]

    for (name, key, desc), weight in zip(dims, weights):
        s = scores[key]
        print(f"  {name:<18}  {s:>3}/100  {grade(s)}  {bar(s, 22)}  (weight {int(weight*100)}%)")
        print(f"  {'':18}  {desc}")
        print(f"  {'':18}  Tip: {tips[key]}")
        print()

    print("-" * W)
    print("  RAW METRICS USED")
    print("-" * W)
    print(f"  Files          : {m['total_files']:<6}  Ideal: 8-35")
    print(f"  Avg LOC/file   : {m['avg_loc_per_file']:<6}  Ideal: 40-200")
    print(f"  Max depth      : {m['max_depth']:<6}  Ideal: 2-5")
    print(f"  Struct density : {m['structural_density']:<6}  Ideal: 2-12")
    print(f"  Largest ratio  : {m['largest_file_ratio']:<6}  Ideal: <0.4")
    print(f"  Func/file      : {m['functions_per_file']:<6}  Ideal: 1-8")
    print(f"  Functions      : {m['function_count']:<6}")
    print(f"  Classes        : {m['class_count']:<6}")
    print(f"  Imports        : {m['import_count']:<6}")
    print(f"  Large files    : {m['large_file_count']:<6}  (>300 lines)")

    known = scores["_known_fols"]
    if known:
        print(f"  Key folders    : {', '.join(known)}")

    print()
    print("-" * W)
    print("  TOP ACTIONS TO IMPROVE YOUR SCORE")
    print("-" * W)
    print()

    # Rank dimensions by score (lowest first = highest priority)
    dim_scores = [(name, key, scores[key]) for name, key, _ in dims]
    dim_scores.sort(key=lambda x: x[2])

    for i, (name, key, s) in enumerate(dim_scores[:3], 1):
        if s < 85:
            gain = min(15, round((85 - s) * 0.4))
            print(f"  {i}. Fix {name.split('.')[1].strip():<14} (currently {s}/100)")
            print(f"     -> {tips[key]}")
            print(f"     -> Could add ~{gain} points to overall score")
            print()

    print("=" * W)
    print()


# ══════════════════════════════════════════════════════
#  SAVE RESULT TO FILE
# ══════════════════════════════════════════════════════
def save_score_report(m, scores, verdict, verdict_desc, tips):
    output_file = f"score_{m['project_name']}.txt"
    lines = []
    lines.append(f"PROJECT SCORE REPORT — {m['project_name']}")
    lines.append("=" * 64)
    lines.append(f"Overall Score : {scores['overall']} / 100")
    lines.append(f"Verdict       : {verdict}")
    lines.append(f"Summary       : {verdict_desc}")
    lines.append("")
    lines.append("Dimension Scores:")
    for key in ["structure", "complexity", "modularity", "separation", "consistency"]:
        lines.append(f"  {key.capitalize():<14}: {scores[key]}/100")
        lines.append(f"  Tip: {tips[key]}")
    lines.append("")
    lines.append("Raw Metrics:")
    lines.append(f"  Files          : {m['total_files']}")
    lines.append(f"  Avg LOC/file   : {m['avg_loc_per_file']}")
    lines.append(f"  Max depth      : {m['max_depth']}")
    lines.append(f"  Struct density : {m['structural_density']}")
    lines.append(f"  Largest ratio  : {m['largest_file_ratio']}")
    lines.append(f"  Functions      : {m['function_count']}")
    lines.append(f"  Classes        : {m['class_count']}")
    lines.append(f"  Imports        : {m['import_count']}")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Score report saved -> {output_file}")


# ══════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════
def main():
    print()
    print("=" * 64)
    print("  PROJECT SCORING SYSTEM  —  0 to 100")
    print("  5 dimensions: Structure, Complexity, Modularity,")
    print("  Separation, Consistency")
    print("=" * 64)

    # Get path
    if len(sys.argv) > 1:
        project_path = sys.argv[1]
    else:
        print()
        project_path = input("  Enter project folder path: ").strip().strip('"').strip("'")

    if not project_path:
        print("  No path given. Exiting.")
        return

    # Load ML model (optional — enhances report)
    pipeline, le, model_name = load_model()
    if pipeline:
        print(f"  ML model loaded : {model_name}")
    else:
        print("  (No best_model.pkl found — scoring only, no ML confidence)")

    # Scan
    m = scan_project(project_path)
    if m is None:
        return

    # Score
    scores  = compute_scores(m)
    verdict, verdict_desc = score_to_verdict(scores["overall"])

    # ML prediction (if model available)
    ml_label = ml_probs = ml_classes = None
    if pipeline:
        ml_label, ml_probs, ml_classes = get_ml_prediction(m, pipeline, le)

    # Tips
    tips = generate_tips(m, scores)

    # Print report
    print_score_report(m, scores, verdict, verdict_desc, ml_label, ml_probs, ml_classes, tips)

    # Save
    save_score_report(m, scores, verdict, verdict_desc, tips)

    # Loop
    print()
    another = input("  Score another project? (y/n): ").strip().lower()
    if another == "y":
        main()


if __name__ == "__main__":
    main()
