"""
AI Project Structure Evaluator - Multi Project Comparator
===========================================================
Scans MULTIPLE project folders at once and compares them across:
  - LOC & Depth
  - File Type Distribution
  - Folder Structure Patterns
  - Complexity Signals (large files, deep nesting)
  - ML Label: Underengineered / Balanced / Overengineered

Outputs:
  1. Per-project detail in terminal
  2. Side-by-side comparison table in terminal
  3. comparison_results.csv for ML model training

NO extra libraries needed! Uses only Python built-ins.
Just run: python main.py
"""

import os
import csv
import pathlib
from collections import Counter

# ══════════════════════════════════════════════════════════════
#  🔧 SETTINGS
# ══════════════════════════════════════════════════════════════

MAX_DEPTH  = 10
CSV_OUTPUT = "comparison_results.csv"

# Folders to never treat as a scannable project
NOT_A_PROJECT = {
    "node_modules", "dist", "build", ".git", "__pycache__",
    "_theme_files", "_project_starter_", ".vscode", ".idea",
}

# ── AUTO-DETECT all project folders sitting next to main.py ──
# No need to manually update a list ever again!
def discover_projects():
    here     = pathlib.Path(__file__).parent.resolve()
    projects = []

    for item in sorted(here.iterdir()):
        if not item.is_dir():
            continue
        if item.name.startswith(".") or item.name.startswith("_"):
            continue
        if item.name in NOT_A_PROJECT:
            continue
        # For the mega repo: add each subfolder as a separate project
        if item.name == "50projects50days":
            for sub in sorted(item.iterdir()):
                if sub.is_dir() and not sub.name.startswith((".", "_")):
                    projects.append(str(sub))
            continue
        projects.append(str(item))

    return projects

PROJECTS = discover_projects()

# ══════════════════════════════════════════════════════════════
#  🚫 EXCLUDE — Junk files & folders to skip
# ══════════════════════════════════════════════════════════════
EXCLUDE_FILES = {
    "package-lock.json", "package.json",
    "vite.svg", "react.svg",
}

EXCLUDE_FOLDERS = {
    "node_modules", "dist", "build", ".git", "__pycache__"
}

# ══════════════════════════════════════════════════════════════
#  🎯 VECTOR SETTINGS — Fixed order = consistent ML features
# ══════════════════════════════════════════════════════════════
TRACKED_EXTENSIONS = [
    ".jsx", ".js", ".ts", ".tsx",
    ".css", ".scss", ".html",
    ".md", ".json", ".py"
]

TRACKED_FOLDERS = [
    "src", "components", "pages", "utils",
    "hooks", "assets", "lib", "data", "ui", "tests"
]

# ══════════════════════════════════════════════════════════════
#  🧮 COMPLEXITY THRESHOLDS
# ══════════════════════════════════════════════════════════════
LARGE_FILE_LOC       = 300
HIGH_DEPTH           = 5
LOW_AVG_LOC          = 10
HIGH_AVG_LOC         = 200
MAX_FILES_PER_FOLDER = 15


# ──────────────────────────────────────────────────────────────
#  HELPER: Count lines in a file
# ──────────────────────────────────────────────────────────────
def count_lines(filepath):
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


# ──────────────────────────────────────────────────────────────
#  HELPER: Human readable file size
# ──────────────────────────────────────────────────────────────
def human_size(size_bytes):
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


# ──────────────────────────────────────────────────────────────
#  HELPER: Print a divider line
# ──────────────────────────────────────────────────────────────
def divider(char="═", width=70):
    print(char * width)


# ══════════════════════════════════════════════════════════════
#  NEW: Label system from teammate
#  Calculates structural_density & largest_file_ratio
#  then assigns: Underengineered / Balanced / Overengineered
# ══════════════════════════════════════════════════════════════
def classify_project(m):
    """
    FIXED label rules — tuned to work with real mini HTML/JS projects
    AND large React apps so all 3 labels appear in training data.

    Underengineered  — tiny flat projects (HTML/CSS/JS mini apps)
      - total_files <= 5  OR
      - max_depth <= 1  AND avg_loc < 100

    Overengineered   — large deep React/TS apps
      - max_depth >= 4  AND total_files >= 25  AND avg_loc < 100
        (many small files spread very deep = over-split)
      OR
      - total_files >= 40

    Balanced         — healthy medium React apps
      - everything in between
    """

    total_files        = m["total_files"]
    total_loc          = m["total_loc"]
    avg_loc            = m["avg_loc_per_file"]
    max_depth          = m["max_depth"]
    max_loc_single     = m["max_loc_single_file"]
    total_folders      = m["total_folders"]

    structural_density = round(
        total_files / total_folders if total_folders > 0 else 0, 2
    )
    largest_file_ratio = round(
        max_loc_single / total_loc if total_loc > 0 else 0, 2
    )

    # ── Score each label ──
    under_score = 0
    over_score  = 0
    bal_score   = 0

    # UNDERENGINEERED — flat tiny projects
    if total_files <= 5:                          under_score += 3
    if max_depth <= 1:                            under_score += 2
    if total_loc < 100:                           under_score += 2
    if avg_loc > 200 and total_files <= 8:        under_score += 2
    if largest_file_ratio > 0.7:                  under_score += 1
    if structural_density < 2:                    under_score += 1

    # OVERENGINEERED — deep large apps with tiny avg files
    if total_files >= 40:                         over_score  += 3
    if max_depth >= 4 and total_files >= 25:      over_score  += 2
    if avg_loc < 60 and total_files >= 20:        over_score  += 2
    if total_folders >= 15:                       over_score  += 1
    if structural_density > 15:                   over_score  += 1

    # BALANCED — medium healthy projects
    if 5 < total_files < 40:                      bal_score   += 3
    if 2 <= max_depth <= 5:                       bal_score   += 2
    if 40 <= avg_loc <= 250:                      bal_score   += 2
    if largest_file_ratio < 0.5:                  bal_score   += 1
    if 2 <= structural_density <= 12:             bal_score   += 1

    scores = {
        "Underengineered" : under_score,
        "Balanced"        : bal_score,
        "Overengineered"  : over_score,
    }
    label = max(scores, key=scores.get)

    reasons = []
    if label == "Underengineered":
        if total_files <= 5:         reasons.append(f"file_count={total_files} (≤5)")
        if max_depth <= 1:           reasons.append(f"max_depth={max_depth} (≤1)")
        if total_loc < 100:          reasons.append(f"total_loc={total_loc} (<100)")
    elif label == "Overengineered":
        if total_files >= 40:        reasons.append(f"file_count={total_files} (≥40)")
        if max_depth >= 4:           reasons.append(f"max_depth={max_depth} (≥4)")
        if avg_loc < 60:             reasons.append(f"avg_loc={avg_loc} (<60)")
    else:
        reasons.append(f"files={total_files}, depth={max_depth}, avg_loc={avg_loc}, density={structural_density}")

    return {
        "label"              : label,
        "structural_density" : structural_density,
        "largest_file_ratio" : largest_file_ratio,
        "under_score"        : under_score,
        "bal_score"          : bal_score,
        "over_score"         : over_score,
        "reasons"            : reasons,
    }


# ══════════════════════════════════════════════════════════════
#  CORE: Scan ONE project and return all its metrics as a dict
# ══════════════════════════════════════════════════════════════
def scan_project(root_path):
    root = pathlib.Path(root_path).resolve()

    if not root.exists():
        print(f"  ⚠️  WARNING: '{root_path}' folder not found — skipping.")
        return None

    print(f"\n  🔍 Scanning: {root.name}  ({root})")

    total_files        = 0
    total_loc          = 0
    total_size_bytes   = 0
    largest_file       = ("", 0)
    most_loc_file      = ("", 0)
    folder_depths      = []
    all_loc_values     = []
    ext_counter        = Counter()
    folders_found      = set()
    large_file_count   = 0
    files_per_folder   = []
    max_files_1_folder = 0
    class_count        = 0
    function_count     = 0
    import_count       = 0

    for dirpath, dirnames, filenames in os.walk(root):

        dirnames[:] = [
            d for d in dirnames
            if not d.startswith((".", "__"))
            and d not in EXCLUDE_FOLDERS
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
            text_extensions = {
                ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp",
                ".h", ".cs", ".go", ".rb", ".php", ".html", ".css", ".scss",
                ".json", ".xml", ".yaml", ".yml", ".md", ".txt", ".sh", ".sql"
            }
            if ext in text_extensions:
                loc = count_lines(filepath)
                # Count classes, functions, imports for Python/JS/TS files
                if ext in {'.py', '.js', '.ts', '.jsx', '.tsx'}:
                    try:
                        raw = filepath.read_text(encoding='utf-8', errors='ignore')
                        if ext == '.py':
                            class_count    += raw.count('\nclass ')
                            function_count += raw.count('\ndef ')
                            import_count   += raw.count('\nimport ') + raw.count('\nfrom ')
                        else:
                            class_count    += raw.count('\nclass ')
                            function_count += (raw.count('\nfunction ') +
                                               raw.count('\n  function ') +
                                               raw.count('=> {') +
                                               raw.count('=>{'))
                            import_count   += raw.count('\nimport ')
                    except Exception:
                        pass

            total_loc += loc
            if loc > 0:
                all_loc_values.append(loc)

            if loc > LARGE_FILE_LOC:
                large_file_count += 1

            if size > largest_file[1]:
                largest_file = (filepath, size)
            if loc > most_loc_file[1]:
                most_loc_file = (filepath, loc)

        files_per_folder.append(folder_file_count)
        if folder_file_count > max_files_1_folder:
            max_files_1_folder = folder_file_count

    max_depth            = max(folder_depths)       if folder_depths   else 0
    avg_loc              = total_loc // total_files  if total_files > 0 else 0
    max_loc_single       = max(all_loc_values)       if all_loc_values  else 0
    avg_files_per_folder = (
        sum(files_per_folder) // len(files_per_folder)
        if files_per_folder else 0
    )

    complexity_flags = []
    if max_depth > HIGH_DEPTH:                       complexity_flags.append("OVER_NESTED")
    if avg_loc > HIGH_AVG_LOC:                       complexity_flags.append("BLOATED_FILES")
    if avg_loc < LOW_AVG_LOC and total_files > 5:    complexity_flags.append("UNDER_ENGINEERED")
    if large_file_count > 3:                         complexity_flags.append("TOO_MANY_LARGE_FILES")
    if max_files_1_folder > MAX_FILES_PER_FOLDER:    complexity_flags.append("MESSY_FOLDER")
    if not complexity_flags:                         complexity_flags.append("CLEAN")

    ext_vector       = [ext_counter.get(e, 0) for e in TRACKED_EXTENSIONS]
    folder_vector    = [1 if f in folders_found else 0 for f in TRACKED_FOLDERS]
    structure_vector = [total_files, total_loc, avg_loc, max_depth, largest_file[1], max_loc_single]
    final_vector     = structure_vector + ext_vector + folder_vector

    metrics = {
        "project_name"         : root.name,
        "total_files"          : total_files,
        "total_loc"            : total_loc,
        "avg_loc_per_file"     : avg_loc,
        "max_depth"            : max_depth,
        "max_loc_single_file"  : max_loc_single,
        "total_size_kb"        : round(total_size_bytes / 1024, 1),
        "largest_file_name"    : largest_file[0].name if largest_file[0] else "N/A",
        "largest_file_kb"      : round(largest_file[1] / 1024, 1),
        "ext_counts"           : dict(ext_counter),
        "ext_vector"           : ext_vector,
        "total_folders"        : len(folder_depths),
        "avg_files_per_folder" : avg_files_per_folder,
        "max_files_1_folder"   : max_files_1_folder,
        "folder_vector"        : folder_vector,
        "folders_found"        : sorted(folders_found),
        "large_file_count"     : large_file_count,
        "class_count"          : class_count,
        "function_count"       : function_count,
        "import_count"         : import_count,
        "complexity_flags"     : complexity_flags,
        "final_vector"         : final_vector,
    }

    # ── Run teammate's label classifier ──
    classification = classify_project(metrics)
    metrics["label"]               = classification["label"]
    metrics["structural_density"]  = classification["structural_density"]
    metrics["largest_file_ratio"]  = classification["largest_file_ratio"]
    metrics["under_score"]         = classification["under_score"]
    metrics["bal_score"]           = classification["bal_score"]
    metrics["over_score"]          = classification["over_score"]
    metrics["label_reasons"]       = classification["reasons"]

    return metrics


# ══════════════════════════════════════════════════════════════
#  DISPLAY: Print per-project detail
# ══════════════════════════════════════════════════════════════
def print_project_detail(m):
    divider("─")
    print(f"  📁  {m['project_name']}")
    divider("─")
    print(f"  Total Files           : {m['total_files']}")
    print(f"  Total LOC             : {m['total_loc']:,}")
    print(f"  Avg LOC / File        : {m['avg_loc_per_file']}")
    print(f"  Max Folder Depth      : {m['max_depth']}")
    print(f"  Max LOC (1 file)      : {m['max_loc_single_file']:,}")
    print(f"  Total Size            : {m['total_size_kb']} KB")
    print(f"  Largest File          : {m['largest_file_name']} ({m['largest_file_kb']} KB)")
    print(f"  Total Folders         : {m['total_folders']}")
    print(f"  Avg Files / Folder    : {m['avg_files_per_folder']}")
    print(f"  Max Files in 1 Folder : {m['max_files_1_folder']}")
    print(f"  Structural Density    : {m['structural_density']}")
    print(f"  Largest File Ratio    : {m['largest_file_ratio']}")

    print(f"\n  📂 Folders Found      : {', '.join(m['folders_found'])}")

    print(f"\n  📄 File Types:")
    for ext, count in sorted(m["ext_counts"].items(), key=lambda x: -x[1]):
        bar = "█" * min(count, 30)
        print(f"       {ext:<8} : {count:>3}  {bar}")

    print(f"\n  ⚠️  Complexity Flags   : {', '.join(m['complexity_flags'])}")

    # Label with emoji
    label = m["label"]
    emoji = "🟢" if label == "Balanced" else ("🔴" if label == "Overengineered" else "🟡")
    print(f"\n  {emoji}  ML LABEL            : {label}")
    print(f"      Scores  → Under:{m['under_score']}  Balanced:{m['bal_score']}  Over:{m['over_score']}")
    print(f"      Reasons → {', '.join(m['label_reasons'])}")

    print(f"\n  🔢 Final Vector       : {m['final_vector']}")


# ══════════════════════════════════════════════════════════════
#  DISPLAY: Side-by-side comparison table
# ══════════════════════════════════════════════════════════════
def print_comparison_table(all_metrics):
    names = [m["project_name"] for m in all_metrics]
    col   = 20
    hdr   = f"  {'METRIC':<32}" + "".join(f"{n:>{col}}" for n in names)

    print("\n")
    divider()
    print("  📊  SIDE-BY-SIDE COMPARISON TABLE")
    divider()
    print(hdr)
    print("  " + "─" * (32 + col * len(names)))

    rows = [
        ("Total Files",             "total_files",           ""),
        ("Total LOC",               "total_loc",             ","),
        ("Avg LOC / File",          "avg_loc_per_file",      ""),
        ("Max Folder Depth",        "max_depth",             ""),
        ("Max LOC (1 file)",        "max_loc_single_file",   ","),
        ("Total Size (KB)",         "total_size_kb",         ""),
        ("Total Folders",           "total_folders",         ""),
        ("Avg Files / Folder",      "avg_files_per_folder",  ""),
        ("Max Files in 1 Folder",   "max_files_1_folder",    ""),
        ("Large Files (>300 LOC)",  "large_file_count",      ""),
        ("Structural Density",      "structural_density",    ""),
        ("Largest File Ratio",      "largest_file_ratio",    ""),
    ]

    for label, key, fmt in rows:
        vals = ""
        for m in all_metrics:
            v = m[key]
            vals += f"{v:>{col},}" if fmt == "," else f"{v:>{col}}"
        print(f"  {label:<32}{vals}")

    # File type distribution
    print(f"\n  {'─'*32}")
    print(f"  {'FILE TYPE DISTRIBUTION':<32}")
    print(f"  {'─'*32}")
    all_exts = sorted(set(ext for m in all_metrics for ext in m["ext_counts"]))
    for ext in all_exts:
        vals = "".join(
            f"{m['ext_counts'].get(ext, 0):>{col}}"
            for m in all_metrics
        )
        print(f"  {ext:<32}{vals}")

    # Folder presence
    print(f"\n  {'─'*32}")
    print(f"  {'FOLDER PRESENCE':<32}")
    print(f"  {'─'*32}")
    for folder in TRACKED_FOLDERS:
        vals = ""
        for m in all_metrics:
            symbol = "✅" if folder in m["folders_found"] else "❌"
            vals += f"{symbol:>{col}}"
        print(f"  {folder:<32}{vals}")

    # ML Labels
    print(f"\n  {'─'*32}")
    print(f"  {'ML LABELS (teammate rules)':<32}")
    print(f"  {'─'*32}")
    for m in all_metrics:
        label = m["label"]
        emoji = "🟢" if label == "Balanced" else ("🔴" if label == "Overengineered" else "🟡")
        print(f"  {m['project_name']:<32}: {emoji} {label}  (U:{m['under_score']} B:{m['bal_score']} O:{m['over_score']})")

    divider()


# ══════════════════════════════════════════════════════════════
#  SAVE: Write results to CSV for ML model training
# ══════════════════════════════════════════════════════════════
def save_csv(all_metrics):
    if not all_metrics:
        return

    base_cols = [
        "project_name",
        "total_files", "total_loc", "avg_loc_per_file",
        "max_depth", "max_loc_single_file",
        "total_size_kb", "largest_file_kb",
        "total_folders", "avg_files_per_folder", "max_files_1_folder",
        "large_file_count",
        "structural_density", "largest_file_ratio",  # ← new teammate metrics
    ]
    ext_cols    = [f"ext_{e.replace('.','')}"  for e in TRACKED_EXTENSIONS]
    folder_cols = [f"folder_{f}"               for f in TRACKED_FOLDERS]
    label_cols  = ["label", "under_score", "bal_score", "over_score", "complexity_flags"]
    all_cols    = base_cols + ext_cols + folder_cols + label_cols

    with open(CSV_OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols)
        writer.writeheader()
        for m in all_metrics:
            row = {col: m.get(col, "") for col in base_cols}
            for ext, col in zip(TRACKED_EXTENSIONS, ext_cols):
                row[col] = m["ext_counts"].get(ext, 0)
            for folder, col in zip(TRACKED_FOLDERS, folder_cols):
                row[col] = 1 if folder in m["folders_found"] else 0
            row["label"]             = m["label"]
            row["under_score"]       = m["under_score"]
            row["bal_score"]         = m["bal_score"]
            row["over_score"]        = m["over_score"]
            row["complexity_flags"]  = " | ".join(m["complexity_flags"])
            writer.writerow(row)

    print(f"\n  💾  CSV saved  →  {CSV_OUTPUT}")
    print(f"      Columns    :  {len(all_cols)}")
    print(f"      Rows       :  {len(all_metrics)} project(s)")
    print(f"      ✅ Ready for ML model training!")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main():
    divider()
    print("  🚀  AI PROJECT STRUCTURE EVALUATOR — MULTI PROJECT MODE")
    divider()
    print(f"  Projects to scan : {len(PROJECTS)}")
    for p in PROJECTS:
        print(f"    → {p}")

    all_metrics = []
    for project_path in PROJECTS:
        metrics = scan_project(project_path)
        if metrics:
            all_metrics.append(metrics)

    if not all_metrics:
        print("\n  ❌ No valid projects found. Check your PROJECTS list.")
        return

    print("\n")
    divider()
    print("  📋  PER-PROJECT DETAILS")
    divider()
    for m in all_metrics:
        print_project_detail(m)

    print_comparison_table(all_metrics)

    divider()
    print("  💾  SAVING CSV FOR ML MODEL")
    divider()
    save_csv(all_metrics)

    divider()
    print("  ✅  ALL DONE!")
    divider()




# ══════════════════════════════════════════════════════════════
#  📊 GRAPHS — Runs automatically after scanning
#  Install once: pip install matplotlib seaborn pandas
# ══════════════════════════════════════════════════════════════
def generate_graphs(all_metrics):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import seaborn as sns
        import pandas as pd
    except ImportError:
        print("\n  ⚠️  Graphs skipped — run: pip install matplotlib seaborn pandas")
        return

    # Build dataframe
    rows = []
    for m in all_metrics:
        rows.append({
            "project"             : m["project_name"],
            "total_files"         : m["total_files"],
            "total_folders"       : m["total_folders"],
            "max_depth"           : m["max_depth"],
            "avg_loc_per_file"    : m["avg_loc_per_file"],
            "largest_file_loc"    : m["max_loc_single_file"],
            "files_per_folder"    : m["avg_files_per_folder"],
            "depth_to_file_ratio" : round(m["max_depth"] / m["total_files"] if m["total_files"] > 0 else 0, 3),
            "loc_variance"        : m["structural_density"],
            "structural_density"  : m["structural_density"],
            "largest_file_ratio"  : m["largest_file_ratio"],
            "label"               : m["label"],
        })
    df = pd.DataFrame(rows)

    color_map = {
        "Underengineered" : "#f5a623",
        "Balanced"        : "#4caf50",
        "Overengineered"  : "#e74c3c",
    }
    project_colors = [color_map[m["label"]] for m in all_metrics]
    projects       = [m["project_name"]     for m in all_metrics]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("AI Project Structure Evaluator — Visual Analysis", fontsize=16, fontweight="bold")
    sns.set_style("whitegrid")

    # Graph 1: Files vs Folders scatter
    ax1 = axes[0, 0]
    x = [m["total_files"]  for m in all_metrics]
    y = [m["total_folders"] for m in all_metrics]
    ax1.scatter(x, y, c=project_colors, s=200, zorder=5)
    for i, name in enumerate(projects):
        ax1.annotate(name, (x[i], y[i]), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax1.set_xlabel("Total Files")
    ax1.set_ylabel("Total Folders")
    ax1.set_title("Files vs Folders")

    # Graph 2: Avg LOC per file bar
    ax2 = axes[0, 1]
    ax2.bar(projects, [m["avg_loc_per_file"] for m in all_metrics], color=project_colors, edgecolor="white")
    ax2.axhline(y=50,  color="green", linestyle="--", alpha=0.6, label="Min healthy (50)")
    ax2.axhline(y=400, color="red",   linestyle="--", alpha=0.6, label="Max healthy (400)")
    ax2.set_ylabel("Avg LOC / File")
    ax2.set_title("Avg LOC per File")
    ax2.legend(fontsize=7)
    ax2.tick_params(axis="x", rotation=15)

    # Graph 3: Max depth bar
    ax3 = axes[0, 2]
    ax3.bar(projects, [m["max_depth"] for m in all_metrics], color=project_colors, edgecolor="white")
    ax3.axhline(y=2, color="green", linestyle="--", alpha=0.6, label="Min healthy (2)")
    ax3.axhline(y=6, color="red",   linestyle="--", alpha=0.6, label="Max healthy (6)")
    ax3.set_ylabel("Max Depth")
    ax3.set_title("Max Folder Depth")
    ax3.legend(fontsize=7)
    ax3.tick_params(axis="x", rotation=15)

    # Graph 4: Density vs File Ratio scatter
    ax4 = axes[1, 0]
    x = [m["structural_density"] for m in all_metrics]
    y = [m["largest_file_ratio"] for m in all_metrics]
    ax4.scatter(x, y, c=project_colors, s=200, zorder=5)
    ax4.axvline(x=2,   color="green",  linestyle="--", alpha=0.4)
    ax4.axvline(x=15,  color="red",    linestyle="--", alpha=0.4)
    ax4.axhline(y=0.4, color="orange", linestyle="--", alpha=0.4, label="Ratio threshold (0.4)")
    for i, name in enumerate(projects):
        ax4.annotate(name, (x[i], y[i]), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax4.set_xlabel("Structural Density")
    ax4.set_ylabel("Largest File Ratio")
    ax4.set_title("Density vs File Ratio")
    ax4.legend(fontsize=7)

    # Graph 5: Correlation heatmap (same as teammate's)
    ax5 = axes[1, 1]
    heatmap_cols = [
        "total_files", "total_folders", "max_depth",
        "avg_loc_per_file", "largest_file_loc",
        "files_per_folder", "depth_to_file_ratio", "loc_variance"
    ]
    available = [c for c in heatmap_cols if c in df.columns]
    if len(available) >= 2:
        corr = df[available].corr().round(2)
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax5, linewidths=0.5,
            annot_kws={"size": 7}, cbar_kws={"shrink": 0.8}
        )
        ax5.set_title("Correlation Heatmap")
        ax5.tick_params(axis="x", rotation=45, labelsize=7)
        ax5.tick_params(axis="y", rotation=0,  labelsize=7)
    else:
        ax5.text(0.5, 0.5, "Need more projects\nfor correlation", ha="center", va="center")
        ax5.set_title("Correlation Heatmap")

    # Graph 6: ML Label score breakdown stacked bar
    ax6 = axes[1, 2]
    under_s = [m["under_score"] for m in all_metrics]
    bal_s   = [m["bal_score"]   for m in all_metrics]
    over_s  = [m["over_score"]  for m in all_metrics]
    x_pos   = range(len(projects))
    ax6.bar(x_pos, under_s, label="Underengineered", color="#f5a623", edgecolor="white")
    ax6.bar(x_pos, bal_s,   bottom=under_s, label="Balanced", color="#4caf50", edgecolor="white")
    ax6.bar(x_pos, over_s,  bottom=[u+b for u,b in zip(under_s, bal_s)], label="Overengineered", color="#e74c3c", edgecolor="white")
    ax6.set_xticks(list(x_pos))
    ax6.set_xticklabels(projects, rotation=15, fontsize=8)
    ax6.set_ylabel("Rule Matches")
    ax6.set_title("ML Label Score Breakdown")
    ax6.legend(fontsize=7)

    # Shared legend
    legend_patches = [mpatches.Patch(color=v, label=k) for k, v in color_map.items()]
    fig.legend(handles=legend_patches, loc="upper right", title="Label", fontsize=8)

    plt.tight_layout()
    graph_file = "project_analysis_graphs.png"
    plt.savefig(graph_file, dpi=150, bbox_inches="tight")
    print(f"\n  📊  Graphs saved  →  {graph_file}")
    plt.show()


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Step 1: Scan + print + save CSV
    main()

    # Step 2: Re-scan same projects to generate graphs
    all_metrics_for_graphs = []
    for project_path in PROJECTS:
        m = scan_project(project_path)
        if m:
            all_metrics_for_graphs.append(m)
    if all_metrics_for_graphs:
        generate_graphs(all_metrics_for_graphs)
