import os
import tempfile
import zipfile
import shutil
from flask import Flask, request, jsonify, render_template

import scoring_system

app = Flask(__name__)

# Pre-load ML model so it's ready
pipeline, le, model_name = scoring_system.load_model()
print(f"Loaded model: {model_name}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    
    if not file.filename.endswith('.zip'):
        return jsonify({'error': 'Only ZIP files are supported'}), 400

    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(temp_dir, file.filename)
    file.save(zip_path)

    # Extract
    extract_folder = os.path.join(temp_dir, "extracted")
    os.makedirs(extract_folder, exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_folder)
    except Exception as e:
        shutil.rmtree(temp_dir)
        return jsonify({'error': f'Failed to extract ZIP: {str(e)}'}), 400

    # Find the actual project root if it was zipped as a single folder
    project_root = extract_folder
    items = os.listdir(extract_folder)
    # Check if there is only one item and it's a directory
    if len(items) == 1 and bool(os.path.isdir(os.path.join(extract_folder, items[0]))):
        project_root = os.path.join(extract_folder, items[0])

    try:
        # Scan
        m = scoring_system.scan_project(project_root)
        if m is None:
            return jsonify({'error': 'No recognizable files found to analyze'}), 400
            
        scores = scoring_system.compute_scores(m)
        verdict, verdict_desc = scoring_system.score_to_verdict(scores["overall"])
        tips = scoring_system.generate_tips(m, scores)
        
        ml_label = ml_probs = ml_classes = None
        if pipeline:
            ml_label, ml_probs, ml_classes = scoring_system.get_ml_prediction(m, pipeline, le)

        # Build response payload
        results = {
            "project_name": m["project_name"],
            "overall_score": scores["overall"],
            "verdict": verdict,
            "verdict_desc": verdict_desc,
            "metrics": {
                "total_files": m["total_files"],
                "total_loc": m["total_loc"],
                "avg_loc_per_file": m["avg_loc_per_file"],
                "max_depth": m["max_depth"],
                "total_folders": m["total_folders"],
                "functions": m["function_count"],
                "classes": m["class_count"],
                "imports": m["import_count"]
            },
            "scores": {
                "structure": scores["structure"],
                "complexity": scores["complexity"],
                "modularity": scores["modularity"],
                "separation": scores["separation"],
                "consistency": scores["consistency"]
            },
            "tips": tips,
            "ml": {
                "label": ml_label,
                "confidence": round(max(ml_probs) * 100, 1) if ml_probs is not None else None,
                "classes": ml_classes,
                "probs": [round(float(p) * 100, 1) for p in ml_probs] if ml_probs is not None else []
            }
        }
        
    except Exception as e:
        results = {'error': f'Analysis failed: {str(e)}'}
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

    if 'error' in results:
        return jsonify(results), 500
    return jsonify(results), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)
