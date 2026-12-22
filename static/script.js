const form = document.getElementById("predict-form");
const errorBox = document.getElementById("error");
const submitBtn = document.getElementById("submit-btn");
const resultCard = document.getElementById("result");

// Turn "study_hours_per_week" into "Study Hours Per Week"
const prettify = (name) =>
  name.replace("_encoded", "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

// ---------- Load model info when the page opens ----------
async function loadModelInfo() {
  try {
    const res = await fetch("/api/model-info");
    const info = await res.json();

    document.getElementById("acc").textContent = info.accuracy + "%";
    document.getElementById("category-acc").textContent = (info.category_accuracy ?? "-") + "%";
    document.getElementById("r2").textContent = info.r2;
    document.getElementById("samples").textContent = info.samples;

    const container = document.getElementById("importance");
    const max = info.importance[0].value;

    info.importance.slice(0, 6).forEach((item) => {
      const row = document.createElement("div");
      row.className = "imp-row";

      const name = document.createElement("span");
      name.textContent = prettify(item.feature);

      const bar = document.createElement("div");
      bar.className = "imp-bar";
      const fill = document.createElement("div");
      fill.className = "imp-fill";
      fill.style.width = (item.value / max) * 100 + "%";
      bar.appendChild(fill);

      const pct = document.createElement("span");
      pct.textContent = (item.value * 100).toFixed(1) + "%";

      row.append(name, bar, pct);
      container.appendChild(row);
    });
  } catch {
    console.error("Could not load model info. Is the Flask server running?");
  }
}

// ---------- Submit the form to the Python backend ----------
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting...";

  const payload = Object.fromEntries(new FormData(form).entries());

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    showResult(data);
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.hidden = false;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict Performance";
  }
});

function showResult(data) {
  const badge = document.getElementById("badge");
  badge.textContent = data.letter;
  badge.className = "badge " + (data.will_pass ? "pass" : "fail");

  document.getElementById("grade").textContent =
    (data.will_pass ? "Likely to PASS" : "Likely to FAIL") +
    " · Predicted grade: " + data.predicted_grade + "/100" +
    " · Category: " + data.category;
  document.getElementById("risk").textContent = data.risk + " risk of failing";

  const bar = document.getElementById("prob-bar");
  bar.style.width = data.pass_probability + "%";
  bar.style.background =
    data.pass_probability >= 75 ? "#16a34a" :
    data.pass_probability >= 45 ? "#f59e0b" : "#dc2626";

  document.getElementById("prob-text").textContent = data.pass_probability + "% chance of passing";

  resultCard.hidden = false;
  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

loadModelInfo();