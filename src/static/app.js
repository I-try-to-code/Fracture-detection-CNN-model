/**
 * RadAI Diagnostic Application Frontend Logic
 */
document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const dropzone = document.getElementById("dropzone");
    const dropzoneContent = document.getElementById("dropzone-content");
    const fileInput = document.getElementById("file-input");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const btnRemoveImage = document.getElementById("btn-remove-image");
    
    const samplesGrid = document.getElementById("samples-grid");
    const modelSelect = document.getElementById("model-select");
    const thresholdSlider = document.getElementById("threshold-slider");
    const thresholdValBadge = document.getElementById("threshold-val-badge");
    const thresholdDescription = document.getElementById("threshold-description");
    const presetChips = document.querySelectorAll(".preset-chip");
    const btnAnalyze = document.getElementById("btn-analyze");
    
    const emptyState = document.getElementById("empty-state");
    const loadingState = document.getElementById("loading-state");
    const diagnosticCard = document.getElementById("diagnostic-card");
    
    const verdictBanner = document.getElementById("verdict-banner");
    const verdictIcon = document.getElementById("verdict-icon");
    const verdictTitle = document.getElementById("verdict-title");
    const verdictRisk = document.getElementById("verdict-risk");
    const verdictProb = document.getElementById("verdict-prob");
    
    const meterBarFill = document.getElementById("meter-bar-fill");
    const meterMarker = document.getElementById("meter-marker");
    const meterThresholdMarker = document.getElementById("meter-threshold-marker");
    
    const imgOriginal = document.getElementById("img-original");
    const imgHeatmap = document.getElementById("img-heatmap");
    const imgOverlay = document.getElementById("img-overlay");
    const recText = document.getElementById("rec-text");
    
    const metaModel = document.getElementById("meta-model");
    const metaLatency = document.getElementById("meta-latency");
    const metaThreshold = document.getElementById("meta-threshold");
    const gpuText = document.getElementById("gpu-text");

    let currentBase64Image = null;

    // 1. Fetch Backend Metadata & Samples
    fetchModelsMetadata();
    fetchSampleCases();

    function fetchModelsMetadata() {
        fetch("/api/models")
            .then(res => res.json())
            .then(data => {
                if (data.gpu_name) {
                    gpuText.textContent = `${data.gpu_name} Active`;
                }
            })
            .catch(err => console.log("Metadata note:", err));
    }

    function fetchSampleCases() {
        fetch("/api/samples")
            .then(res => res.json())
            .then(data => {
                samplesGrid.innerHTML = "";
                if (data.samples && data.samples.length > 0) {
                    data.samples.forEach(sample => {
                        const item = document.createElement("div");
                        item.className = "sample-item";
                        item.dataset.b64 = sample.image_base64;
                        item.dataset.title = sample.title;

                        const isFracture = sample.true_label === "FRACTURED";
                        item.innerHTML = `
                            <img src="${sample.image_base64}" alt="${sample.title}">
                            <span class="sample-name">${sample.title.split(' ')[0]} ${sample.title.split(' ')[1]}</span>
                            <span class="sample-tag ${isFracture ? 'fracture' : 'normal'}">${sample.true_label}</span>
                        `;

                        item.addEventListener("click", () => {
                            document.querySelectorAll(".sample-item").forEach(s => s.classList.remove("selected"));
                            item.classList.add("selected");
                            setImage(sample.image_base64);
                        });

                        samplesGrid.appendChild(item);
                    });
                } else {
                    samplesGrid.innerHTML = "<p class='dropzone-hint'>No test samples found</p>";
                }
            })
            .catch(err => {
                samplesGrid.innerHTML = "<p class='dropzone-hint'>Ready for upload</p>";
            });
    }

    // 2. File Upload & Drag-and-Drop
    dropzone.addEventListener("click", () => fileInput.click());

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("drag-over");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please upload a valid image radiograph file.");
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            document.querySelectorAll(".sample-item").forEach(s => s.classList.remove("selected"));
            setImage(e.target.result);
        };
        reader.readAsDataURL(file);
    }

    function setImage(base64Str) {
        currentBase64Image = base64Str;
        imagePreview.src = base64Str;
        dropzoneContent.style.display = "none";
        previewContainer.style.display = "block";
        btnAnalyze.disabled = false;
    }

    btnRemoveImage.addEventListener("click", (e) => {
        e.stopPropagation();
        currentBase64Image = null;
        imagePreview.src = "";
        dropzoneContent.style.display = "block";
        previewContainer.style.display = "none";
        btnAnalyze.disabled = true;
        fileInput.value = "";
        document.querySelectorAll(".sample-item").forEach(s => s.classList.remove("selected"));
        showEmptyState();
    });

    // 3. Threshold Slider & Presets
    thresholdSlider.addEventListener("input", (e) => {
        updateThreshold(parseFloat(e.target.value));
    });

    presetChips.forEach(chip => {
        chip.addEventListener("click", () => {
            const val = parseFloat(chip.dataset.val);
            thresholdSlider.value = val;
            updateThreshold(val);
        });
    });

    function updateThreshold(val) {
        thresholdValBadge.textContent = val.toFixed(2);
        meterMarker.style.left = `${val * 100}%`;
        meterThresholdMarker.textContent = `Threshold: ${Math.round(val * 100)}%`;

        presetChips.forEach(c => {
            c.classList.toggle("active", parseFloat(c.dataset.val) === val);
        });

        if (val <= 0.25) {
            thresholdDescription.innerHTML = `<strong>High-Sensitivity ER Triage Mode (τ = ${val.toFixed(2)}):</strong> Maximizes recall to catch subtle hairline fractures. Zero false negatives priority.`;
        } else if (val >= 0.75) {
            thresholdDescription.innerHTML = `<strong>High-Specificity Rule-Out Mode (τ = ${val.toFixed(2)}):</strong> Only flags high-confidence fractures to minimize false positive alarms.`;
        } else {
            thresholdDescription.innerHTML = `<strong>Standard Diagnostic Mode (τ = ${val.toFixed(2)}):</strong> Balanced operating point for routine orthopedics review.`;
        }

        // If results are already showing, dynamically re-evaluate verdict
        if (diagnosticCard.style.display !== "none" && currentPredictionResult) {
            renderVerdict(currentPredictionResult, val);
        }
    }

    // 4. Run Analysis API Request
    let currentPredictionResult = null;

    btnAnalyze.addEventListener("click", () => {
        if (!currentBase64Image) return;

        const selectedModel = modelSelect.value;
        const currentThreshold = parseFloat(thresholdSlider.value);

        showLoadingState();

        fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                image_base64: currentBase64Image,
                model: selectedModel,
                threshold: currentThreshold
            })
        })
        .then(res => {
            if (!res.ok) throw new Error(`Server returned HTTP ${res.status}`);
            return res.json();
        })
        .then(data => {
            currentPredictionResult = data;
            renderResults(data, currentThreshold);
        })
        .catch(err => {
            alert(`Inference failed: ${err.message}`);
            showEmptyState();
        });
    });

    function showLoadingState() {
        emptyState.style.display = "none";
        diagnosticCard.style.display = "none";
        loadingState.style.display = "flex";
        btnAnalyze.disabled = true;
    }

    function showEmptyState() {
        emptyState.style.display = "flex";
        diagnosticCard.style.display = "none";
        loadingState.style.display = "none";
    }

    function renderResults(data, threshold) {
        loadingState.style.display = "none";
        diagnosticCard.style.display = "flex";
        btnAnalyze.disabled = false;

        // Radiograph views
        imgOriginal.src = data.original_base64;
        imgHeatmap.src = data.gradcam_heatmap_base64;
        imgOverlay.src = data.gradcam_overlay_base64;

        // Meta info
        metaModel.textContent = data.architecture;
        metaLatency.textContent = data.latency_ms;
        metaThreshold.textContent = `τ = ${threshold.toFixed(2)}`;

        // Verdict & Probability
        renderVerdict(data, threshold);
    }

    function renderVerdict(data, threshold) {
        const prob = data.probability;
        const isFractured = prob >= threshold;

        // Clinical formatting: avoid overconfident 100.0% or 0.0%
        let displayProb = "";
        const pct = prob * 100;
        if (pct >= 99.5) {
            displayProb = "> 99.5%";
        } else if (pct <= 0.1) {
            displayProb = "< 0.1%";
        } else {
            displayProb = `${pct.toFixed(1)}%`;
        }

        verdictProb.textContent = displayProb;
        meterBarFill.style.width = `${Math.min(Math.max(prob * 100, 2), 100)}%`;

        verdictBanner.className = `verdict-banner ${isFractured ? 'fracture' : 'normal'}`;

        if (isFractured) {
            verdictTitle.textContent = "FRACTURE DETECTED";
            verdictRisk.textContent = prob >= 0.85 ? "Critical / High-Confidence Pathology" : "Suspicious / Moderate-Confidence Pathology";
            verdictIcon.innerHTML = `
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                    <line x1="12" y1="9" x2="12" y2="13"/>
                    <line x1="12" y1="17" x2="12.01" y2="17"/>
                </svg>
            `;
            recText.textContent = data.recommendation || "Cortical bone discontinuity and structural disruption identified. Urgent orthopedics review advised.";
        } else {
            verdictTitle.textContent = "NORMAL / NO FRACTURE";
            verdictRisk.textContent = "Intact Cortical Bone Alignment";
            verdictIcon.innerHTML = `
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="20 6 9 17 4 12"/>
                </svg>
            `;
            recText.textContent = "Intact bony trabeculae without gross fracture line or joint space widening.";
        }
    }
});
