/* ═══════════════════════════════════════════════════════════════════
   Face Recognition Dashboard — Frontend
   ═══════════════════════════════════════════════════════════════════ */

// ── Status polling ───────────────────────────────────────────────────────────
async function pollStatus() {
  try {
    const d = await fetch("/api/status").then(r => r.json());
    const badge = document.getElementById("model-badge");

    if (d.model_ready) {
      badge.textContent  = "✅ מודל מוכן";
      badge.className    = "badge ok";
    } else {
      setTimeout(pollStatus, 1200);
    }

    document.getElementById("people-badge").textContent =
      `👥 ${d.people_count} אנשים`;

  } catch { setTimeout(pollStatus, 2000); }
}

// ── People list ──────────────────────────────────────────────────────────────
async function loadPeople() {
  const d = await fetch("/api/people").then(r => r.json());
  const list = document.getElementById("people-list");
  const cnt  = document.getElementById("people-cnt");
  cnt.textContent = d.people.length;
  document.getElementById("people-badge").textContent =
    `👥 ${d.people.length} אנשים`;

  if (!d.people.length) {
    list.innerHTML = `<div style="color:var(--muted);font-size:12px;text-align:center;padding:14px 0">
      אין אנשים — הוסף על ידי אימון
    </div>`;
    return;
  }

  list.innerHTML = d.people.map(name => `
    <div class="chip">
      <span>👤&nbsp;${esc(name)}</span>
      <button class="chip-del" title="מחק" onclick="deletePerson('${esc(name)}')">✕</button>
    </div>
  `).join("");
}

async function deletePerson(name) {
  if (!confirm(`למחוק את "${name}" מהמאגר?`)) return;
  await fetch(`/api/people/${encodeURIComponent(name)}`, { method: "DELETE" });
  loadPeople();
  toast(`🗑️ "${name}" נמחק`);
}

// ── Training ─────────────────────────────────────────────────────────────────
function startTraining() {
  const name  = document.getElementById("t-name").value.trim();
  const query = document.getElementById("t-query").value.trim();

  if (!name) { toast("⚠️ נא להזין שם", "warn"); return; }

  const btn     = document.getElementById("train-btn");
  const progDiv = document.getElementById("train-prog");
  const bar     = document.getElementById("prog-bar");
  const msg     = document.getElementById("prog-msg");

  btn.disabled = true;
  progDiv.style.display = "block";
  bar.style.width = "0%";
  msg.textContent = "מתחיל…";
  msg.style.color = "var(--muted)";

  const es = new EventSource(
    `/api/train?name=${enc(name)}&query=${enc(query)}`
  );

  es.onmessage = e => {
    const d = JSON.parse(e.data);
    bar.style.width  = d.progress + "%";
    msg.textContent  = d.message;

    if (d.status === "done") {
      msg.style.color = "var(--success)";
      es.close();
      btn.disabled = false;
      toast(d.message, "success");
      loadPeople();
      setTimeout(() => { progDiv.style.display = "none"; }, 4000);
    }
    if (d.status === "error") {
      msg.style.color = "var(--danger)";
      es.close();
      btn.disabled = false;
      toast("❌ " + d.message, "error");
    }
  };

  es.onerror = () => {
    es.close();
    btn.disabled = false;
    progDiv.style.display = "none";
    toast("❌ שגיאת חיבור", "error");
  };
}

// ── Identify uploaded image ───────────────────────────────────────────────────
async function identifyImage(input) {
  const file = input.files[0];
  if (!file) return;

  const resultEl = document.getElementById("id-result");
  resultEl.innerHTML = `<span style="color:var(--muted)">🔍 מזהה…</span>`;

  const fd = new FormData();
  fd.append("file", file);

  const d = await fetch("/api/identify", { method: "POST", body: fd })
    .then(r => r.json()).catch(() => null);

  input.value = "";

  if (!d || !d.faces) {
    resultEl.innerHTML = `<span style="color:var(--danger)">❌ שגיאה</span>`;
    return;
  }
  if (d.faces.length === 0) {
    resultEl.innerHTML = `<span style="color:var(--warn)">⚠️ לא נמצאו פנים</span>`;
    return;
  }

  resultEl.innerHTML = d.faces.map(f => {
    const known = f.name !== "לא ידוע";
    const pct   = Math.round(f.confidence * 100);
    return `
      <div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--border)">
        <span style="color:${known ? "var(--success)" : "var(--danger)"}">
          ${known ? "✅" : "❓"}&nbsp;${esc(f.name)}
        </span>
        <span style="color:var(--muted)">${pct}%</span>
      </div>`;
  }).join("");
}

// ── Who Passed By — SSE ──────────────────────────────────────────────────────
function startLogSSE() {
  const es = new EventSource("/api/events");
  es.onmessage = e => {
    const d = JSON.parse(e.data);
    renderLog(d.log, d.unique, d.total);
  };
  es.onerror = () => { setTimeout(startLogSSE, 4000); es.close(); };
}

function renderLog(entries, unique, total) {
  document.getElementById("s-unique").textContent = unique;
  document.getElementById("s-total").textContent  = total;

  const list = document.getElementById("log-list");
  if (!entries.length) {
    list.innerHTML = `<div style="color:var(--muted);font-size:12px;text-align:center;padding:20px 0">
      אין זיהויים עדיין
    </div>`;
    return;
  }

  list.innerHTML = [...entries].reverse().map(e => {
    const pct = Math.round(e.confidence * 100);
    return `
      <div class="log-entry">
        <div>
          <div class="log-name">👤&nbsp;${esc(e.name)}</div>
          <div class="conf-bar"><div class="conf-fill" style="width:${pct}%"></div></div>
        </div>
        <div class="log-meta">${e.time}<br>${pct}%</div>
      </div>`;
  }).join("");
}

async function clearLog() {
  await fetch("/api/log/clear", { method: "POST" });
  renderLog([], 0, 0);
  toast("🗑️ היומן נוקה");
}

// ── Mobile camera modal ───────────────────────────────────────────────────────
let _mobileStream = null;

async function openMobile() {
  const modal = document.getElementById("mobile-modal");
  const video = document.getElementById("mobile-video");
  modal.classList.add("open");
  try {
    _mobileStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: 640, height: 480 }
    });
    video.srcObject = _mobileStream;
  } catch (err) {
    document.getElementById("mobile-result").textContent =
      "❌ לא ניתן לגשת למצלמה: " + err.message;
  }
}

function closeMobile() {
  if (_mobileStream) { _mobileStream.getTracks().forEach(t => t.stop()); _mobileStream = null; }
  document.getElementById("mobile-modal").classList.remove("open");
  document.getElementById("mobile-video").srcObject = null;
}

async function snapMobile() {
  const video   = document.getElementById("mobile-video");
  const canvas  = document.getElementById("mobile-canvas");
  const result  = document.getElementById("mobile-result");

  if (!_mobileStream) { result.textContent = "❌ מצלמה לא פעילה"; return; }

  canvas.width  = video.videoWidth  || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext("2d").drawImage(video, 0, 0);

  result.textContent = "🔍 מזהה…";

  canvas.toBlob(async blob => {
    const fd = new FormData();
    fd.append("file", blob, "frame.jpg");
    const d = await fetch("/api/mobile_frame", { method: "POST", body: fd })
      .then(r => r.json()).catch(() => null);

    if (!d || !d.faces.length) {
      result.innerHTML = `<span style="color:var(--warn)">⚠️ לא נמצאו פנים</span>`;
      return;
    }
    result.innerHTML = d.faces.map(f => {
      const known = f.name !== "לא ידוע";
      return `<div style="color:${known ? "var(--success)" : "var(--danger)"}">
        ${known ? "✅" : "❓"} ${esc(f.name)} — ${Math.round(f.confidence*100)}%
      </div>`;
    }).join("");
  }, "image/jpeg", 0.85);
}

// ── Toast ────────────────────────────────────────────────────────────────────
function toast(msg, type = "info") {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  el.style.borderColor =
    type === "success" ? "var(--success)" :
    type === "error"   ? "var(--danger)"  :
    type === "warn"    ? "var(--warn)"    : "var(--border)";
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.style.display = "none"; }, 3500);
}

// ── Utils ────────────────────────────────────────────────────────────────────
const enc = s => encodeURIComponent(s);
function esc(s) {
  return String(s)
    .replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

// ── Init ─────────────────────────────────────────────────────────────────────
pollStatus();
loadPeople();
startLogSSE();
