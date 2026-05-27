const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const uploadSection = document.getElementById('upload-section');
const loadingSection = document.getElementById('loading');
const resultsSection = document.getElementById('results-section');
const btnReset = document.getElementById('btn-reset');

// Drag Events
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleUpload(e.dataTransfer.files[0]);
    }
});

dropZone.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length) {
        handleUpload(fileInput.files[0]);
    }
});

btnReset.addEventListener('click', () => {
    resultsSection.classList.add('hidden');
    uploadSection.classList.remove('hidden');
    dropZone.classList.remove('hidden');
    fileInput.value = '';
    
    // Reset animations
    const ring = document.querySelector('.circular-score');
    ring.style.background = 'conic-gradient(var(--glass-bg) 0%, transparent 0%)';
    document.querySelectorAll('.progress').forEach(p => p.style.width = '0%');
});

async function handleUpload(file) {
    if (!file.name.toLowerCase().endsWith('.zip')) {
        alert('Please upload a ZIP file containing the project directory.');
        return;
    }

    // Show Loading
    dropZone.classList.add('hidden');
    loadingSection.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Failed to analyze project');
        }

        populateResults(data);
        
        loadingSection.classList.add('hidden');
        uploadSection.classList.add('hidden');
        resultsSection.classList.remove('hidden');
        
        animateResults(data.scores, data.overall_score, data.ml);
        
    } catch (error) {
        alert(error.message);
        loadingSection.classList.add('hidden');
        dropZone.classList.remove('hidden');
    }
}

function getGradeColor(score) {
    if (score >= 86) return 'var(--neon-green)';
    if (score >= 71) return 'var(--neon-cyan)';
    if (score >= 56) return 'var(--neon-yellow)';
    if (score >= 41) return 'var(--neon-yellow)';
    return 'var(--neon-red)';
}

function getScoreColorGrad(score) {
    if (score >= 86) return 'linear-gradient(90deg, #059669, #10b981)';
    if (score >= 71) return 'linear-gradient(90deg, #0891b2, #06b6d4)';
    if (score >= 41) return 'linear-gradient(90deg, #d97706, #f59e0b)';
    return 'linear-gradient(90deg, #dc2626, #ef4444)';
}

function populateResults(data) {
    document.getElementById('project-name').innerText = data.project_name;
    document.getElementById('overall-score').innerText = data.overall_score;
    
    // Verdict
    const vBadge = document.getElementById('ml-verdict');
    vBadge.innerText = data.verdict;
    const cleanVerdict = data.verdict.toLowerCase().replace(/\s/g, '');
    vBadge.className = `verdict badge ${cleanVerdict}`;
    
    document.getElementById('verdict-desc').innerText = data.verdict_desc;

    // Metrics
    document.getElementById('m-files').innerText = data.metrics.total_files;
    document.getElementById('m-loc').innerText = data.metrics.total_loc.toLocaleString();
    document.getElementById('m-avg-loc').innerText = data.metrics.avg_loc_per_file;
    document.getElementById('m-depth').innerText = data.metrics.max_depth;
    document.getElementById('m-folders').innerText = data.metrics.total_folders;
    document.getElementById('m-functions').innerText = data.metrics.functions;

    // Dimensions text
    const dims = ['structure', 'complexity', 'modularity', 'separation', 'consistency'];
    dims.forEach(d => {
        document.getElementById(`s-${d}`).innerText = `${data.scores[d]}/100`;
        document.getElementById(`t-${d}`).innerText = data.tips[d] || 'Healthy indicator.';
        
        // Dynamically style gradients based on score
        const progress = document.getElementById(`p-${d}`);
        progress.style.background = getScoreColorGrad(data.scores[d]);
    });
    
    // ML Confidence HTML
    const confContainer = document.getElementById('ml-confidence-bars');
    confContainer.innerHTML = '';
    
    if (data.ml && data.ml.classes) {
        data.ml.classes.forEach((lbl, i) => {
            const prob = data.ml.probs[i];
            let color = 'var(--neon-green)';
            if(lbl === 'Overengineered') color = 'var(--neon-red)';
            if(lbl === 'Underengineered') color = 'var(--neon-yellow)';
            
            // Generate glowing drop shadow based on color
            let shadow = 'none';
            if (prob > 10) {
                if(lbl === 'Overengineered') shadow = '0 0 10px rgba(239, 68, 68, 0.4)';
                else if(lbl === 'Underengineered') shadow = '0 0 10px rgba(245, 158, 11, 0.4)';
                else shadow = '0 0 10px rgba(16, 185, 129, 0.4)';
            }
            
            confContainer.innerHTML += `
                <div class="conf-row">
                    <div class="conf-header"><span style="color: rgba(255,255,255,0.9)">${lbl}</span><span style="font-family: monospace; color: ${color}">${prob}%</span></div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill" style="width: 0%; background: ${color}; box-shadow: ${shadow}" data-width="${prob}%"></div>
                    </div>
                </div>
            `;
        });
    } else {
        confContainer.innerHTML = '<p class="tip">ML model confidence unavailable.</p>';
    }
}

function animateResults(scores, overall, ml) {
    // Score ring
    setTimeout(() => {
        const ring = document.querySelector('.circular-score');
        const deg = (overall / 100) * 360;
        const color = getGradeColor(overall);
        ring.style.background = `conic-gradient(${color} ${deg}deg, rgba(255,255,255,0.05) ${deg}deg)`;
        ring.style.boxShadow = `0 0 25px ${color}40`; // Add transparency to hex
        
        // Progress bars
        Object.keys(scores).forEach(k => {
            const bar = document.getElementById(`p-${k}`);
            if(bar) bar.style.width = `${scores[k]}%`;
        });
        
        // ML bars
        document.querySelectorAll('.conf-bar-fill').forEach(bar => {
            bar.style.width = bar.getAttribute('data-width');
        });
    }, 100);
}
