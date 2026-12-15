const app = document.querySelector("[data-model]");
const model = app.dataset.model;
const input = document.querySelector("#messageInput");
const sensitivitySelect = document.querySelector("#sensitivitySelect");
const button = document.querySelector("#analyzeButton");
const charCount = document.querySelector("#charCount");
const result = document.querySelector("#result");
const resultTitle = document.querySelector("#resultTitle");
const resultReason = document.querySelector("#resultReason");
const confidence = document.querySelector("#confidence");
const modelStatus = document.querySelector("#modelStatus");
const evidence = document.querySelector("#matches");
const contextResult = document.querySelector("#contextResult");
const contextTitle = document.querySelector("#contextTitle");
const contextReason = document.querySelector("#contextReason");
const contextConfidence = document.querySelector("#contextConfidence");
const contextComparison = document.querySelector("#contextComparison");
const contextEvidence = document.querySelector("#contextEvidence");
let qwenDevice = "cpu";
const sensitivityNames = {
  strict: "Nghiêm",
  balanced: "Cân bằng",
  lenient: "Thoáng"
};

async function requestClassification(modelKey, text, sensitivity) {
  const response = await fetch("/api/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: modelKey, text, sensitivity })
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Lỗi máy chủ (${response.status})`);
  }
  return payload;
}

function renderEvidence(container, phrases) {
  if (!container) {
    return;
  }
  container.replaceChildren();
  for (const phrase of phrases || []) {
    const chip = document.createElement("span");
    chip.className = "match";
    chip.textContent = phrase;
    container.append(chip);
  }
}

async function analyze() {
  const text = input.value.trim();
  const sensitivity = sensitivitySelect.value;
  if (!text) {
    input.focus();
    return;
  }
  button.disabled = true;
  const startedAt = performance.now();
  button.textContent = "Đang phân tích… 0 giây";
  modelStatus.textContent = model === "qwen"
    ? `Qwen đang xử lý trên ${qwenDevice.startsWith("cuda") ? "GPU" : "CPU"}`
    : "Đang chạy cục bộ";
  result.className = "result hidden";
  if (contextResult) {
    contextResult.className = "result context-result hidden";
  }
  const progressTimer = window.setInterval(() => {
    const seconds = Math.floor((performance.now() - startedAt) / 1000);
    button.textContent = `Đang phân tích… ${seconds} giây`;
  }, 1000);

  try {
    const payload = await requestClassification(model, text, sensitivity);

    const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
    result.className = `result ${payload.label}`;
    resultTitle.textContent = payload.title;
    resultReason.textContent = `${payload.reason} (Mức độ: ${sensitivityNames[sensitivity]}; thời gian: ${elapsed} giây.)`;
    confidence.textContent = payload.confidence == null
      ? "Không có xác suất"
      : `Độ tin cậy: ${(payload.confidence * 100).toFixed(1)}%`;
    renderEvidence(evidence, payload.evidence);

    if (model === "visobert" && (payload.label === "safe" || payload.contextual_assessment)) {
      contextResult.className = "result context-result pending-result";
      contextTitle.textContent = "Đang kiểm tra ngữ cảnh…";
      contextReason.textContent = "ViSoBERT dự đoán CLEAN; Qwen đang kiểm tra xem câu có hàm ý xúc phạm hay không.";
      contextComparison.textContent = "";
      contextConfidence.textContent = "";
      modelStatus.textContent = `Qwen đang kiểm tra trên ${qwenDevice.startsWith("cuda") ? "GPU" : "CPU"}`;

      const contextStartedAt = performance.now();
      contextReason.textContent = payload.contextual_assessment
        ? "Đã nhận diện cách viết mã hướng tới người nghe; Qwen đang kiểm tra câu gốc để đối chiếu."
        : "ViSoBERT dự đoán CLEAN; Qwen đang kiểm tra xem câu có hàm ý xúc phạm hay không.";
      try {
        const contextual = await requestClassification("qwen", text, sensitivity);
        const contextElapsed = ((performance.now() - contextStartedAt) / 1000).toFixed(1);
        const useContextAssessment = contextual.label === "safe" && payload.contextual_assessment;
        const finalAssessment = useContextAssessment ? payload.contextual_assessment : contextual;
        contextResult.className = `result context-result ${finalAssessment.label}`;
        contextTitle.textContent = finalAssessment.title;
        contextReason.textContent = useContextAssessment
          ? `${finalAssessment.reason} Qwen chưa nhận ra hàm ý này; hãy xem đây là cảnh báo ngữ cảnh, không phải nhãn do ViSoBERT dự đoán.`
          : `${contextual.reason} (Thời gian kiểm tra: ${contextElapsed} giây.)`;
        contextComparison.textContent = `ViSoBERT gốc: ${payload.title} (${(payload.confidence * 100).toFixed(1)}%).${payload.contextual_assessment ? ` Qwen: ${contextual.title}.` : ""}`;
        contextConfidence.textContent = useContextAssessment
          ? "Cảnh báo ngữ cảnh · mã hóa + cấu trúc câu"
          : "Nhận định theo ngữ cảnh của Qwen";
        renderEvidence(contextEvidence, useContextAssessment ? ["44"] : contextual.evidence);
        modelStatus.textContent = "Đã kiểm tra xong";
      } catch (error) {
        if (payload.contextual_assessment) {
          contextResult.className = `result context-result ${payload.contextual_assessment.label}`;
          contextTitle.textContent = payload.contextual_assessment.title;
          contextReason.textContent = `${payload.contextual_assessment.reason} Qwen không khả dụng: ${error.message}`;
          contextComparison.textContent = `ViSoBERT gốc: ${payload.title} (${(payload.confidence * 100).toFixed(1)}%).`;
          contextConfidence.textContent = "Cảnh báo ngữ cảnh · mã hóa + cấu trúc câu";
          renderEvidence(contextEvidence, ["44"]);
        } else {
          contextResult.className = "result context-result error-result";
          contextTitle.textContent = "Không kiểm tra được ngữ cảnh";
          contextReason.textContent = error.message;
          contextComparison.textContent = `Kết quả ViSoBERT vẫn là ${payload.title}; chưa có nhận định thứ hai từ Qwen.`;
          contextConfidence.textContent = "";
        }
        modelStatus.textContent = "Qwen kiểm tra thất bại";
      }
    } else {
      modelStatus.textContent = "Sẵn sàng";
    }
  } catch (error) {
    result.className = "result error-result";
    resultTitle.textContent = "Không thể phân tích";
    resultReason.textContent = error.message;
    confidence.textContent = "";
    modelStatus.textContent = "Có lỗi";
  } finally {
    window.clearInterval(progressTimer);
    button.disabled = false;
    button.textContent = model === "qwen"
      ? "Phân tích bằng Qwen"
      : "Phân loại và kiểm tra ngữ cảnh";
  }
}

input.addEventListener("input", () => {
  charCount.textContent = `${input.value.length} / 2000`;
  updateQwenLink();
});

sensitivitySelect.addEventListener("change", updateQwenLink);

input.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    analyze();
  }
});

button.addEventListener("click", analyze);

function updateQwenLink() {
  const qwenLink = document.querySelector("#qwenLink");
  if (qwenLink) {
    qwenLink.href = `/qwen.html?text=${encodeURIComponent(input.value)}&sensitivity=${sensitivitySelect.value}`;
  }
}

const initialText = new URLSearchParams(window.location.search).get("text");
const initialSensitivity = new URLSearchParams(window.location.search).get("sensitivity");
if (Object.prototype.hasOwnProperty.call(sensitivityNames, initialSensitivity)) {
  sensitivitySelect.value = initialSensitivity;
}
if (initialText) {
  input.value = initialText.slice(0, 2000);
  charCount.textContent = `${input.value.length} / 2000`;
}
updateQwenLink();

fetch("/api/status")
  .then(response => response.json())
  .then(status => {
    qwenDevice = status.qwen_device || "cpu";
    if (status.loaded.includes(model)) {
      modelStatus.textContent = "Đã tải model";
    } else if (model === "qwen" && qwenDevice.startsWith("cuda")) {
      modelStatus.textContent = "GPU sẵn sàng";
    } else {
      modelStatus.textContent = "Sẵn sàng tải model";
    }
  })
  .catch(() => {
    modelStatus.textContent = "Không kết nối được máy chủ";
  });
