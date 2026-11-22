// Margin Notes: a tiny no-build frontend for the Compliance Assistant API.
const $ = (s) => document.querySelector(s);
const state = { token: null, tenant: null, role: null, jobs: [], current: null, overrides: {} };

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.add("hidden"), 3200);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: { "Content-Type": "application/json", ...(state.token ? { Authorization: `Bearer ${state.token}` } : {}), ...(opts.headers || {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(`${res.status}: ${detail}`);
  }
  return res;
}

// ---------------------------------------------------------------- auth
async function signIn(e) {
  e?.preventDefault();
  const tenant = $("#tenant").value, role = $("#role").value;
  const res = await api("/auth/token", { method: "POST", body: JSON.stringify({ user: `${role}@${tenant}`, tenant_id: tenant, role }) });
  state.token = (await res.json()).access_token;
  state.tenant = tenant;
  state.role = role;
  state.jobs = await (await api("/gap-analyses")).json();
  $("#whoami").textContent = `✓ ${role} @ ${tenant}`;
  $("#gap-tenant").textContent = tenant;
  renderJobs();
  state.jobs.filter((j) => ["pending", "running", "resume_requested"].includes(j.status)).forEach((j) => poll(j.id));
  try { sessionStorage.setItem("mn-login", JSON.stringify({ tenant, role })); } catch {}
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${t.dataset.tab}`));
  })
);
function openTab(name) { document.querySelector(`.tab[data-tab="${name}"]`).click(); }

// ---------------------------------------------------------------- ask
function renderAnswer(text, streaming) {
  // [DORA Art. 19(4)] or [S1] -> highlighted citation chips
  const html = esc(text)
    .replace(/\[((?:DORA|MiCA|S)[^\]]{0,40})\]/g, (_, c) => `<span class="cite" data-cite="${c}">${c}</span>`)
    .replace(/_([^_]+)_\s*$/, "<em>$1</em>")
    .split(/\n{2,}/).map((p) => `<p>${p}</p>`).join("");
  $("#answer").innerHTML = html + (streaming ? '<span class="caret"></span>' : "");
}

function renderSources(sources) {
  $("#margin").innerHTML = sources.map((s) => `
    <div class="note" data-id="${esc(s.id)}" data-citation="${esc(s.citation)}">
      <h4>${esc(s.id ? s.id + " · " : "")}${esc(s.citation)}</h4>
      <div class="heading">${esc(s.heading || "")}</div>
      ${s.quote ? `<p>${esc(s.quote)}</p>` : ""}
    </div>`).join("");
}

$("#answer").addEventListener("click", (e) => {
  const c = e.target.closest(".cite");
  if (!c) return;
  const key = c.dataset.cite;
  const note = [...document.querySelectorAll(".note")].find((n) => n.dataset.id === key || n.dataset.citation === key);
  if (note) {
    note.scrollIntoView({ behavior: "smooth", block: "center" });
    note.classList.add("flash");
    setTimeout(() => note.classList.remove("flash"), 900);
  }
});

async function ask(e) {
  e.preventDefault();
  if (!state.token) await signIn();
  const question = $("#question").value.trim();
  if (question.length < 3) return toast("Ask a real question.");
  const btn = $("#ask-form button[type=submit]");
  btn.disabled = true;
  $("#trail").innerHTML = "";
  $("#stamp").className = "stamp hidden";
  $("#margin").innerHTML = "";
  let text = "";
  renderAnswer("", true);
  const trail = (t) => $("#trail").insertAdjacentHTML("beforeend", `<span>${esc(t)}</span>`);
  try {
    const res = await api("/qa/stream", { method: "POST", body: JSON.stringify({ question, celex: $("#act").value || null }) });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const data = block.split("\n").find((l) => l.startsWith("data: "));
        if (!data) continue;
        const ev = JSON.parse(data.slice(6));
        if (ev.type === "route") trail(`supervisor: ${ev.route}`);
        else if (ev.type === "sources") { trail(`retrieved ${ev.sources.length} provisions`); renderSources(ev.sources); }
        else if (ev.type === "token") { text += ev.text; renderAnswer(text, true); }
        else if (ev.type === "retry") { trail(`verifier sent it back: ${ev.feedback || ""}`); text = ""; }
        else if (ev.type === "verification") trail(ev.passed ? "verifier: supported" : `verifier: ${ev.issues.length} issue(s)`);
        else if (ev.type === "error") throw new Error(ev.error);
        else if (ev.type === "final") {
          if (ev.cached) trail("served from cache");
          renderAnswer(ev.answer || "", false);
          if (ev.citations?.length) renderSources(ev.citations);
          const ok = ev.status === "verified";
          const st = $("#stamp");
          st.textContent = ok ? "verified" : "unverified";
          st.className = `stamp ${ok ? "ok" : "warn"}`;
        }
      }
    }
  } catch (err) {
    renderAnswer(`Something went wrong: ${err.message}`, false);
  } finally {
    btn.disabled = false;
  }
}
$("#ask-form").addEventListener("submit", ask);
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => { $("#question").value = c.textContent; $("#ask-form").requestSubmit(); }));
$("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); } });

// ---------------------------------------------------------------- gap
function coverageBar(summary) {
  if (!summary || !summary.total) return "";
  const pct = (k) => (100 * (summary[k] || 0)) / summary.total;
  return `<div class="bar"><i class="c-covered" style="width:${pct("covered")}%"></i><i class="c-partial" style="width:${pct("partial")}%"></i><i class="c-missing" style="width:${pct("missing")}%"></i></div>`;
}

function renderJobs() {
  $("#jobs").innerHTML = state.jobs.map((j) => `
    <li class="job">
      <div>
        <div><b>${esc(j.celex === "32022R2554" ? "DORA" : j.celex)}</b> · articles ${esc((j.articles || ["core"]).join(", "))}</div>
        <div class="id">${esc(j.id)}${j.summary ? ` · ${j.summary.covered} covered / ${j.summary.partial} partial / ${j.summary.missing} missing` : ""}</div>
      </div>
      <div>
        <span class="status ${esc(j.status)}">${esc(j.status.replace("_", " "))}</span>
        ${j.status === "awaiting_review" || j.status === "completed" || j.status === "rejected" ? `<button class="btn" data-open="${esc(j.id)}">open</button>` : ""}
      </div>
      ${coverageBar(j.summary)}
    </li>`).join("");
}

$("#jobs").addEventListener("click", (e) => {
  const id = e.target.dataset?.open;
  if (id) { loadReview(id); openTab("review"); }
});

async function poll(id) {
  for (let i = 0; i < 600; i++) {
    const job = await (await api(`/gap-analyses/${id}`)).json();
    const idx = state.jobs.findIndex((j) => j.id === id);
    if (idx >= 0) state.jobs[idx] = job;
    renderJobs();
    if (state.current?.id === id) renderReview(job);
    if (["awaiting_review", "completed", "rejected", "failed"].includes(job.status)) {
      if (job.status === "awaiting_review") toast("Gap analysis is waiting for your review.");
      return job;
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
}

$("#gap-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.token) await signIn();
  const articles = $("#gap-articles").value.split(/[,\s]+/).map((s) => s.trim()).filter(Boolean);
  try {
    const job = await (await api("/gap-analyses", { method: "POST", body: JSON.stringify({ celex: $("#gap-act").value, articles }) })).json();
    state.jobs.unshift(job);
    renderJobs();
    poll(job.id);
  } catch (err) { toast(err.message); }
});

// ---------------------------------------------------------------- review
async function loadReview(id) {
  state.overrides = {};
  const job = await (await api(`/gap-analyses/${id}`)).json();
  renderReview(job);
}

function renderReview(job) {
  state.current = job;
  $("#review-empty").classList.add("hidden");
  $("#review").classList.remove("hidden");
  $("#review-title").textContent = `${job.celex === "32022R2554" ? "DORA" : job.celex} gap analysis`;
  $("#review-meta").textContent = `${job.id} · ${job.status.replace("_", " ")} · articles ${(job.articles || []).join(", ")}`;
  const s = job.summary || {};
  $("#tally").innerHTML = ["covered", "partial", "missing"].map((k) => `<div><b class="verdict-n">${s[k] ?? 0}</b>${k}</div>`).join("");
  const editable = job.status === "awaiting_review" && state.role === "analyst";
  $("#rows").innerHTML = job.assessments.map((a) => {
    const cov = state.overrides[a.obligation_id] || a.coverage;
    const ev = (a.evidence || []).map((e) => `${esc(e.policy || "")} › ${esc(e.heading || e.id)}`).join("<br>");
    return `<tr class="${state.overrides[a.obligation_id] ? "changed" : ""}">
      <td>${esc(a.provision_ref.replace(/^art_(\w+)\.(\w+)$/, "Art. $1($2)").replace(/^art_/, "Art. "))}</td>
      <td>${esc(a.obligation_text)}</td>
      <td>${editable
        ? `<select class="verdict ${cov}" data-ob="${esc(a.obligation_id)}">${["covered", "partial", "missing"].map((o) => `<option ${o === cov ? "selected" : ""}>${o}</option>`).join("")}</select>`
        : `<span class="verdict ${cov}">${cov}</span>`}
        ${a.verified ? "" : '<span class="unverified">unverified</span>'}</td>
      <td><div class="ev">${ev || "—"}</div><div class="why">${esc(a.rationale)} (conf. ${a.confidence.toFixed(2)})</div></td>
    </tr>`;
  }).join("");
  $("#decide").classList.toggle("hidden", !editable);
}

$("#rows").addEventListener("change", (e) => {
  const sel = e.target.closest("select[data-ob]");
  if (!sel) return;
  const original = state.current.assessments.find((a) => a.obligation_id === sel.dataset.ob).coverage;
  if (sel.value === original) delete state.overrides[sel.dataset.ob];
  else state.overrides[sel.dataset.ob] = sel.value;
  renderReview(state.current);
});

document.querySelectorAll("[data-decision]").forEach((b) => b.addEventListener("click", async () => {
  const job = state.current;
  try {
    await api(`/gap-analyses/${job.id}/decision`, {
      method: "POST",
      body: JSON.stringify({ decision: b.dataset.decision, comment: $("#comment").value || null, overrides: Object.keys(state.overrides).length ? state.overrides : null }),
    });
    toast(`Decision recorded: ${b.dataset.decision}. Resuming the agent…`);
    state.overrides = {};
    $("#comment").value = "";
    if (!state.jobs.find((j) => j.id === job.id)) state.jobs.unshift(job);
    poll(job.id);
  } catch (err) { toast(err.message); }
}));

// ---------------------------------------------------------------- boot
$("#login").addEventListener("submit", (e) => signIn(e).catch((err) => toast(err.message)));
try {
  const saved = JSON.parse(sessionStorage.getItem("mn-login") || "null");
  if (saved) { $("#tenant").value = saved.tenant; $("#role").value = saved.role; }
} catch {}
signIn().catch((err) => toast(`API not reachable: ${err.message}`));
