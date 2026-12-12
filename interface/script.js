const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const digitEl = document.getElementById("predicted-digit");
const barsEl = document.getElementById("bars");

function clearCanvas() {
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function drawBars(probs, best) {
  barsEl.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const pct = probs ? probs[d] * 100 : 0;
    const row = document.createElement("div");
    row.className = "bar-row" + (d === best ? " best" : "");
    row.innerHTML =
      `<span class="digit">${d}</span>` +
      `<div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>` +
      `<span class="pct">${pct.toFixed(1)}%</span>`;
    barsEl.appendChild(row);
  }
}

// ---- Drawing ----
let drawing = false;
ctx.lineWidth = 20;
ctx.lineCap = "round";
ctx.lineJoin = "round";
ctx.strokeStyle = "white";

function pos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height),
  };
}

canvas.addEventListener("pointerdown", (e) => {
  drawing = true;
  const p = pos(e);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineTo(p.x + 0.01, p.y + 0.01);   // makes a dot on a single click
  ctx.stroke();
});
canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const p = pos(e);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
});
window.addEventListener("pointerup", () => { drawing = false; });

// ---- Buttons ----
document.getElementById("clear-btn").addEventListener("click", () => {
  clearCanvas();
  digitEl.textContent = "–";
  drawBars(null, -1);
});

document.getElementById("predict-btn").addEventListener("click", async () => {
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: canvas.toDataURL("image/png") }),
  });
  const data = await res.json();
  if (!res.ok) {
    digitEl.textContent = "?";
    drawBars(null, -1);
    return;
  }
  digitEl.textContent = data.prediction;
  drawBars(data.probabilities, data.prediction);
});

clearCanvas();
drawBars(null, -1);