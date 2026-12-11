const jobId = document.body.dataset.jobId;
let previousStatus = document.querySelector("#status")?.textContent || "";

function displayMessage(message) {
  if (typeof message === "string") {
    const separator = message.indexOf("\uFF1A");
    const prefix = separator >= 0 ? message.slice(0, separator) : "";
    if (separator >= 0 && prefix.includes("\u7B2C") && prefix.includes("\u6BB5")) {
      return prefix;
    }
  }
  return message || "";
}

async function refreshJob() {
  if (!jobId) return;
  const response = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
  if (!response.ok) return;
  const job = await response.json();
  document.querySelector("#status").textContent = job.status;
  document.querySelector("#progress-label").textContent = `${job.progress}%`;
  document.querySelector("#progress-bar").style.width = `${job.progress}%`;
  document.querySelector("#message").textContent = displayMessage(job.message);
  document.querySelector("#chunks").textContent = `${job.chunks_done}/${job.chunks_total}`;
  if ((job.status === "done" || job.status === "error") && previousStatus !== job.status) {
    window.location.reload();
  }
  previousStatus = job.status;
}

setInterval(refreshJob, 2500);
