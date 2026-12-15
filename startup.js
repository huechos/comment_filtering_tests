const panel = document.querySelector("#modelLoadStatus");

if (panel) {
  const progress = panel.querySelector(".model-load-progress");
  const fill = panel.querySelector(".model-load-progress-fill");
  const summary = panel.querySelector(".model-load-summary");
  const details = panel.querySelector(".model-load-details");
  const modelNames = { qwen: "Qwen", visobert: "ViSoBERT" };

  function updateProgress(percent, isLoading) {
    fill.style.width = `${percent}%`;
    progress.setAttribute("aria-valuenow", String(percent));
    progress.setAttribute("aria-valuetext", `${percent}% · số model đã hoàn tất`);
    progress.classList.toggle("is-loading", isLoading);
  }

  async function pollModelStatus() {
    let finished = false;
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`Máy chủ trả về lỗi ${response.status}.`);
      }

      const payload = await response.json();
      const state = payload.model_load;
      if (!state || typeof state !== "object") {
        throw new Error("Máy chủ không trả trạng thái tải model.");
      }

      const total = Math.max(1, Number(state.total_models) || 1);
      const completed = Math.min(total, Number(state.completed_models) || 0);
      const percent = Math.round((completed / total) * 100);
      const currentModel = modelNames[state.current_model] || state.current_model;

      panel.dataset.state = state.status;
      if (state.status === "ready") {
        updateProgress(100, false);
        summary.textContent = "Tải model thành công";
        details.textContent = "Qwen và ViSoBERT đã sẵn sàng sử dụng.";
        finished = true;
      } else if (state.status === "error") {
        updateProgress(percent, false);
        summary.textContent = "Tải model thất bại";
        details.textContent = state.error || "Không xác định được lỗi khi tải model.";
        finished = true;
      } else {
        updateProgress(percent, true);
        summary.textContent = currentModel
          ? `Đang tải ${currentModel} · ${completed}/${total} model hoàn tất`
          : `Đang chuẩn bị tải model · ${completed}/${total} model hoàn tất`;
        details.textContent = "Lần tải đầu có thể mất vài phút; vui lòng giữ trang này mở.";
      }
    } catch (error) {
      panel.dataset.state = "error";
      updateProgress(0, false);
      summary.textContent = "Chưa kết nối được máy chủ";
      details.textContent = `${error.message} Đang thử kết nối lại…`;
    }

    if (!finished) {
      window.setTimeout(pollModelStatus, 1000);
    }
  }

  pollModelStatus();
}
