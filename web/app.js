const $ = (selector) => document.querySelector(selector);
const fileInput = $("#file-input");
const dropZone = $("#drop-zone");
const preview = $("#preview");
const previewWrap = $("#preview-wrap");
const dropCopy = $("#drop-copy");
const analyseButton = $("#analyse");
const examplesContainer = $("#examples");

let selectedFile = null;
let selectedDataUrl = null;

function setText(selector, text) {
  const element = $(selector);
  if (element) element.textContent = text;
}

function renderMetrics(metrics) {
  const container = $("#metrics");
  container.innerHTML = "";
  [
    ["accuracy", "accuracy"],
    ["macro_f1", "macro F1"],
    ["top2_accuracy", "top-2"],
  ].forEach(([key, label]) => {
    if (metrics[key] === undefined) return;
    const item = document.createElement("div");
    item.className = "metric";
    item.innerHTML = `<strong>${Number(metrics[key]).toFixed(3)}</strong><span>${label}</span>`;
    container.appendChild(item);
  });
}

function showPreview(dataUrl) {
  selectedDataUrl = dataUrl;
  selectedFile = null;
  preview.src = dataUrl;
  previewWrap.classList.remove("hidden");
  dropCopy.classList.add("hidden");
  analyseButton.disabled = false;
}

function resetPreview() {
  selectedFile = null;
  selectedDataUrl = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  previewWrap.classList.add("hidden");
  dropCopy.classList.remove("hidden");
  analyseButton.disabled = true;
  $("#result").classList.add("hidden");
}

function setLocalFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  selectedFile = file;
  selectedDataUrl = null;
  const reader = new FileReader();
  reader.onload = () => {
    preview.src = reader.result;
    previewWrap.classList.remove("hidden");
    dropCopy.classList.add("hidden");
    analyseButton.disabled = false;
  };
  reader.readAsDataURL(file);
}

function renderPrediction(prediction) {
  const result = $("#result");
  result.classList.remove("hidden");
  setText("#defect", prediction.defect);
  setText("#confidence", `${(prediction.confidence * 100).toFixed(1)}% confidence`);
  setText("#defect-code", prediction.label === 0 ? "OK" : prediction.label === 1 ? "SCR" : "STN");

  const probabilityContainer = $("#probabilities");
  probabilityContainer.innerHTML = "";
  Object.entries(prediction.probabilities).forEach(([name, value]) => {
    const row = document.createElement("div");
    row.className = "probability-row";
    row.innerHTML = `<span>${name}</span><div class="track"><div class="fill ${name}" style="width:${value * 100}%"></div></div><span>${Number(value).toFixed(2)}</span>`;
    probabilityContainer.appendChild(row);
  });

  const groups = $("#groups");
  groups.innerHTML = "";
  prediction.groups.forEach((group) => {
    const row = document.createElement("div");
    row.className = "group-row";
    row.innerHTML = `<span>${group.group.replaceAll("_", " ")}</span><div class="track"><div class="fill" style="width:${(group.share || 0) * 100}%"></div></div><span>${Number(group.share || 0).toFixed(2)}</span>`;
    groups.appendChild(row);
  });
  result.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function analyse() {
  if (!selectedFile && !selectedDataUrl) return;
  analyseButton.disabled = true;
  analyseButton.textContent = "Inspecting…";
  try {
    let response;
    if (selectedFile) {
      const body = new FormData();
      body.append("file", selectedFile);
      response = await fetch("/api/predict/upload", { method: "POST", body });
    } else {
      response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: selectedDataUrl }),
      });
    }
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || "Inspection failed");
    }
    renderPrediction(await response.json());
  } catch (error) {
    const result = $("#result");
    result.classList.remove("hidden");
    setText("#defect", "Unavailable");
    setText("#confidence", error.message);
  } finally {
    analyseButton.disabled = false;
    analyseButton.innerHTML = "Run inspection <span>→</span>";
  }
}

function addExample(example) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "example";
  button.innerHTML = `<img src="${example.image}" alt="${example.class_name}" /><span>${example.class_name} · ref</span>`;
  button.addEventListener("click", () => showPreview(example.image));
  examplesContainer.appendChild(button);
}

async function boot() {
  fileInput.addEventListener("change", (event) => setLocalFile(event.target.files[0]));
  ["dragenter", "dragover"].forEach((eventName) =>
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("dragging");
    })
  );
  ["dragleave", "drop"].forEach((eventName) =>
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("dragging");
    })
  );
  dropZone.addEventListener("drop", (event) => setLocalFile(event.dataTransfer.files[0]));
  $("#clear").addEventListener("click", (event) => {
    event.preventDefault();
    resetPreview();
  });
  analyseButton.addEventListener("click", analyse);

  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error("Model unavailable");
    const model = await response.json();
    setText("#model-name", model.best_model.replaceAll("_", " "));
    renderMetrics(model.metrics);
    (model.examples || []).forEach(addExample);
  } catch (error) {
    setText("#model-name", "model not trained");
  }
}

boot();
