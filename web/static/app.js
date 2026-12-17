(() => {
  const $ = (s) => document.querySelector(s);
  const COLORS = { A: "--A", B: "--B", C: "--C", D: "--D" };
  const NAMES = { A: "Premium", B: "Good", C: "Standard", D: "Defective" };
  const col = (g) => getComputedStyle(document.documentElement).getPropertyValue(COLORS[g]).trim();
  let photos = [];          // {name, url, entry}
  let lastSummary = null;

  // ---- theme
  const root = document.documentElement;
  root.dataset.theme = localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  $("#themeBtn").onclick = () => { root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("theme", root.dataset.theme); redrawAll(); };

  // ---- inputs
  const drop = $("#drop");
  $("#pick").onclick = () => $("#file").click();
  $("#cam").onclick = () => $("#camfile").click();
  $("#file").onchange = (e) => run([...e.target.files]);
  $("#camfile").onchange = (e) => run([...e.target.files]);
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file").click(); } };
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => run([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))));
  document.querySelectorAll("[data-sample]").forEach((b) => b.onclick = async () => {
    const r = await fetch(b.dataset.sample); const blob = await r.blob();
    run([new File([blob], b.dataset.sample.split("/").pop(), { type: blob.type })]);
  });
  $("#engine").onchange = () => { if (photos.length) run(photos.map((p) => p.file), true); };
  $("#thr").oninput = () => { $("#thrOut").textContent = $("#thr").value; renderPhotos(); };
  $("#clear").onclick = () => { photos = []; lastSummary = null; $("#results").hidden = true; $("#status").textContent = ""; };
  $("#csv").onclick = exportCsv;

  function setStatus(msg, err = false) { const s = $("#status"); s.textContent = msg; s.className = err ? "err" : ""; }

  async function run(files, regrade = false) {
    if (!files.length) return;
    setStatus(`Grading ${files.length} photo${files.length > 1 ? "s" : ""}…`);
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("engine", $("#engine").value);
    let data;
    try {
      const r = await fetch("/api/grade", { method: "POST", body: fd });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      data = await r.json();
    } catch (e) { setStatus("Could not grade: " + e.message, true); return; }
    photos = files.map((f, i) => ({ file: f, name: f.name, url: URL.createObjectURL(f), entry: data.photos[i] }));
    lastSummary = data.summary;
    const n = data.summary.beans;
    setStatus(n ? `Graded ${n} bean${n > 1 ? "s" : ""} in ${data.seconds}s.` : "No beans found in these photos.", !n);
    $("#results").hidden = false;
    renderSummary(); renderPhotos();
    if (!regrade && n) saveHistory(data.summary, files.length);
  }

  function renderSummary() {
    const s = lastSummary;
    if (!s || !s.beans) { $("#summary").innerHTML = "<p>No beans detected.</p>"; return; }
    const bar = ["A", "B", "C", "D"].map((g) => `<i style="width:${s.percent[g]}%;background:${col(g)}" title="${g}: ${s.counts[g]}"></i>`).join("");
    const leg = ["A", "B", "C", "D"].map((g) => `<span style="--c:${col(g)}">${g} ${NAMES[g]}: ${s.counts[g]} (${s.percent[g].toFixed(0)}%)</span>`).join("");
    $("#summary").innerHTML = `
      <div class="stat"><b>${s.beans}</b><span>beans graded</span></div>
      <div class="stat"><b>${s.lot_index.toFixed(0)}</b><span>lot index (A=100, B=67, C=33, D=0)</span></div>
      <div class="stat"><b>${s.defect_rate.toFixed(0)}%</b><span>grade D (defective)</span></div>
      <div class="dist"><div class="bar">${bar}</div><div class="legend">${leg}</div></div>`;
  }

  function renderPhotos() {
    const thr = +$("#thr").value / 100;
    const host = $("#photos"); host.innerHTML = "";
    photos.forEach((p, pi) => {
      const card = document.createElement("div"); card.className = "card photo";
      const e = p.entry;
      card.innerHTML = `<h4>${escapeHtml(p.name)}</h4>`;
      if (e.error) { card.innerHTML += `<div class="err-msg">${escapeHtml(e.error)}</div>`; host.append(card); return; }
      const stage = document.createElement("div"); stage.className = "stage";
      const img = document.createElement("img"); img.src = p.url; img.alt = "Photo with graded beans outlined";
      const cv = document.createElement("canvas"); stage.append(img, cv); card.append(stage);
      const chips = document.createElement("div"); chips.className = "beans";
      const detail = document.createElement("div"); detail.className = "detail";
      let selected = -1;
      const draw = () => {
        const W = img.clientWidth, H = img.clientHeight; if (!W) return;
        cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio;
        const c = cv.getContext("2d"); c.scale(devicePixelRatio, devicePixelRatio); c.lineJoin = "round";
        e.beans.forEach((b, i) => {
          const colr = col(b.grade);
          c.beginPath(); b.polygon.forEach(([x, y], k) => k ? c.lineTo(x * W, y * H) : c.moveTo(x * W, y * H)); c.closePath();
          c.lineWidth = i === selected ? 4 : 2.5; c.strokeStyle = colr; c.setLineDash(b.confidence < thr ? [6, 4] : []); c.stroke();
          if (i === selected) { c.fillStyle = colr + "33"; c.fill(); }
          const [bx, by] = b.bbox; const label = b.grade; c.font = "600 14px system-ui"; c.setLineDash([]);
          const tx = bx * W, ty = Math.max(by * H - 6, 14);
          c.fillStyle = colr; c.fillRect(tx - 1, ty - 14, 20, 18); c.fillStyle = "#fff"; c.fillText(label, tx + 4, ty);
        });
      };
      const show = (i) => {
        selected = i; draw();
        chips.querySelectorAll(".chip").forEach((el, k) => el.classList.toggle("sel", k === i));
        const b = e.beans[i];
        detail.innerHTML = `<b>Bean ${i + 1}: grade ${b.grade} (${b.label})</b>, ${(b.confidence * 100).toFixed(0)}% confident${b.confidence < thr ? " · flagged for review" : ""}` +
          Object.entries(b.probabilities).map(([g, v]) => `<div class="p" style="--c:${col(g)}"><span>${g} ${NAMES[g]}</span><div class="t"><i style="width:${v * 100}%"></i></div><span>${(v * 100).toFixed(0)}%</span></div>`).join("");
      };
      e.beans.forEach((b, i) => {
        const chip = document.createElement("button"); chip.className = "chip" + (b.confidence < thr ? " low" : "");
        chip.style.setProperty("--c", col(b.grade)); chip.textContent = `#${i + 1} ${b.grade} ${(b.confidence * 100).toFixed(0)}%`;
        chip.onclick = () => show(i); chips.append(chip);
      });
      cv.onclick = (ev) => {
        const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width, y = (ev.clientY - r.top) / r.height;
        const hit = e.beans.findIndex((b) => x >= b.bbox[0] && x <= b.bbox[0] + b.bbox[2] && y >= b.bbox[1] && y <= b.bbox[1] + b.bbox[3]);
        if (hit >= 0) show(hit);
      };
      card.append(chips, detail); host.append(card);
      p.redraw = draw;
      img.complete ? draw() : (img.onload = draw);
      if (e.beans.length === 1) show(0);
      new ResizeObserver(draw).observe(img);
    });
  }
  const redrawAll = () => { renderSummary(); photos.forEach((p) => p.redraw && p.redraw()); };

  function exportCsv() {
    const rows = [["photo", "bean", "grade", "label", "confidence", "p_A", "p_B", "p_C", "p_D"]];
    photos.forEach((p) => (p.entry.beans || []).forEach((b, i) => rows.push([p.name, i + 1, b.grade, b.label, b.confidence.toFixed(4), ...["A", "B", "C", "D"].map((g) => b.probabilities[g].toFixed(4))])));
    const blob = new Blob([rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "bean-grades.csv"; a.click();
  }

  // ---- history (kept in this browser only)
  function saveHistory(s, nPhotos) {
    const h = JSON.parse(localStorage.getItem("lots") || "[]");
    h.unshift({ t: new Date().toISOString(), photos: nPhotos, beans: s.beans, counts: s.counts, lot: s.lot_index, engine: $("#engine").value });
    localStorage.setItem("lots", JSON.stringify(h.slice(0, 25))); renderHistory();
  }
  function renderHistory() {
    const h = JSON.parse(localStorage.getItem("lots") || "[]"); $("#historyWrap").hidden = !h.length;
    $("#history").innerHTML = h.map((l) => `<div class="h"><span>${new Date(l.t).toLocaleString()}</span><span>${l.beans} beans in ${l.photos} photo${l.photos > 1 ? "s" : ""}</span><span>A ${l.counts.A} · B ${l.counts.B} · C ${l.counts.C} · D ${l.counts.D}</span><span>index ${l.lot.toFixed(0)}</span></div>`).join("");
  }
  renderHistory();

  // ---- about
  $("#aboutBtn").onclick = async () => {
    $("#about").showModal();
    const m = await (await fetch("/api/model")).json();
    const t = m.transformer, c = m.classic, b = m.benchmark;
    let html = "<h3>About the model</h3>";
    if (t) {
      const names = Object.values(t.candidates || {}).map(escapeHtml).join(" + ");
      html += `<p>Open-weight vision transformers fine-tuned on bean crops: ${names}. Served: ${t.selected.best.models.map(escapeHtml).join(" + ")}, one pass per bean. An ensemble of both models with 8-view test-time augmentation was also tried (table below) and gave no measurable gain. Scored once on ${t.n_test} held-out beans: <b>${(t.test_accuracy * 100).toFixed(1)}% accuracy</b>, macro-F1 ${t.test_macro_f1.toFixed(3)}.</p>`;
      html += "<h4>Configurations compared (chosen on the validation split)</h4><table><tr><th>Models</th><th>TTA</th><th>Validation</th><th>Test</th></tr>" + t.all_configs.slice(0, 8).map((r) => `<tr><td>${r.models.map(escapeHtml).join(" + ")}</td><td>${r.tta ? "yes" : "no"}</td><td>${(r.val_accuracy * 100).toFixed(1)}%</td><td>${(r.test_accuracy * 100).toFixed(1)}%</td></tr>`).join("") + "</table>";
    } else html += "<p>The transformer weights are not installed, so only the classical model is available. See the README.</p>";
    if (c) html += `<p>The classical model (44 hand-made colour, texture and shape features + XGBoost) reaches ${(c.test_accuracy * 100).toFixed(1)}% on its own held-out set.</p>`;
    if (b) html += "<h4>Backbones compared before fine-tuning (frozen, linear probe, validation set)</h4><table><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th></tr>" + b.map((r) => `<tr><td>${escapeHtml(r.model)}</td><td>${(r.val_accuracy * 100).toFixed(1)}%</td><td>${r.val_macro_f1.toFixed(3)}</td></tr>`).join("") + "</table>";
    if (t) html += `<img src="/assets/transformer_evaluation.png" alt="Confusion matrix and configuration comparison">`;
    html += "<p><small>Limits: trained on Coorg Arabica photographed on paper. Other origins, backgrounds and cameras are untested. Touching beans merge into one blob. Grades are estimates, not a certified grading.</small></p>";
    $("#aboutBody").innerHTML = html;
  };

  // shareable demo link, e.g. /?sample=tray
  const q = new URLSearchParams(location.search).get("sample");
  if (q) document.querySelector(`[data-sample$="/${q}.jpg"]`)?.click();

  function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
})();
