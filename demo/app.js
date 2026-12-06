/* rPPG × LLM Agent demo: replays recorded agent investigations from data.js (window.DEMO_DATA). */
(function () {
  "use strict";
  const D = window.DEMO_DATA;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  if (!D) {
    document.body.innerHTML = '<p style="padding:24px">找不到 data.js，請先執行 build_demo_data.py。</p>';
    return;
  }

  const CATS = [
    ["self_real", "自錄真人"], ["self_real_dark", "自錄真人（刻意調暗）"], ["photo_attack", "照片攻擊（模擬）"],
    ["replay_attack", "翻拍攻擊"], ["web_real", "網路真人影片"], ["web_fake", "Deepfake／AI 生成"], ["synthetic", "合成測試影片"],
  ];
  const CAT_LABEL = Object.fromEntries(CATS);
  const VERDICT = { live: "真人", not_live: "非真人", inconclusive: "無法判定", agent_failed: "Agent 失敗" };
  const TOOL = { video_info: "檢查影片品質", scan: "掃描心跳", compare_regions: "比較各臉部區域", disturbance_timeline: "查看干擾時間軸" };
  const REGION = { forehead: "額頭", left_cheek: "左頰", right_cheek: "右頰", combined: "三區合併" };
  const FLAG = { high_brightness_fluctuation: "亮度變化大", high_head_motion: "頭部移動大", heavy_compression: "壓縮嚴重",
    unstable_face_tracking: "人臉追蹤不穩", too_short: "影片太短" };
  const modelName = (m) => m === "mock" ? "模擬 LLM" : m.replace(/^(qwen2\.5|llama3\.1)_/, "$1:");
  const modeName = (m) => m === "free" ? "預設模式（LLM 決定）" : "嚴格模式（規則把關）";

  const state = { combo: null, video: null, shown: 0, timer: null, method: "combined/POS" };

  // ------------------------------------------------------------------ setup
  function init() {
    const comboSel = $("combo");
    D.combos.forEach((c) => comboSel.add(new Option(`${modelName(c.model)} · ${modeName(c.mode)}`, c.key)));
    const pref = D.combos.find((c) => c.model === "qwen3-14b" && c.mode === "strict") || D.combos[0];
    comboSel.value = pref.key;

    const videoSel = $("video");
    CATS.forEach(([cat, label]) => {
      const names = Object.keys(D.videos).filter((n) => D.videos[n].category === cat).sort();
      if (!names.length) return;
      const g = document.createElement("optgroup");
      g.label = label;
      names.forEach((n) => g.appendChild(new Option(n, n)));
      videoSel.appendChild(g);
    });
    videoSel.value = Object.keys(D.videos).find((n) => D.videos[n].category === "self_real") || Object.keys(D.videos)[0];

    comboSel.onchange = () => select(comboSel.value, videoSel.value);
    videoSel.onchange = () => select(comboSel.value, videoSel.value);
    $("play").onclick = play;
    $("showAll").onclick = () => { stop(); reveal(Infinity); };
    $("reveal").onchange = renderTruth;
    document.querySelectorAll("#methodSeg button").forEach((b) => b.onclick = () => {
      state.method = b.dataset.m;
      document.querySelectorAll("#methodSeg button").forEach((x) => x.classList.toggle("on", x === b));
      renderSpectrum();
    });
    document.querySelectorAll(".tab").forEach((t) => t.onclick = () => showView(t.dataset.view));

    renderTable();
    select(comboSel.value, videoSel.value);
  }

  function showView(view) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === view));
    $("caseView").hidden = view !== "case";
    $("controls").hidden = view !== "case";
    $("tableView").hidden = view !== "table";
  }

  function select(comboKey, video) {
    stop();
    state.combo = comboKey;
    state.video = video;
    $("combo").value = comboKey;
    $("video").value = video;
    renderVideo();
    renderTimeline();
    reveal(Infinity);
  }

  const run = () => (D.runs[state.combo] || {})[state.video];

  // ------------------------------------------------------------------ video panel
  function renderVideo() {
    const v = D.videos[state.video];
    const player = $("player");
    $("noVideo").hidden = true;
    player.hidden = false;
    player.src = v.video_file;
    player.onerror = () => {
      player.hidden = true;
      $("noVideo").hidden = false;
      $("noVideo").querySelector("small").textContent = v.video_file;
    };
    player.play().catch(() => {});
    $("category").textContent = CAT_LABEL[v.category] || v.category;
    const i = v.info;
    const rows = [
      ["長度", `${i.duration_s} 秒`], ["幀率", `${i.fps} fps`], ["解析度", `${i.width}×${i.height}`],
      ["人臉偵測率", i.face_detect_rate == null ? "手動指定區域" : `${Math.round(i.face_detect_rate * 100)}%`],
      ["亮度變化（中位數）", v.lum_median == null ? "—" : `${v.lum_median.toFixed(2)}%`],
      ["頭部移動（中位數）", v.motion_median == null ? "—" : `${v.motion_median.toFixed(2)}%`],
    ];
    $("facts").innerHTML = rows.map(([k, val]) => `<dt>${k}</dt><dd>${esc(val)}</dd>`).join("");
  }

  // ------------------------------------------------------------------ timeline
  function renderTimeline() {
    const r = run();
    const ol = $("timeline");
    ol.innerHTML = "";
    if (!r) {
      ol.innerHTML = '<li class="step">這個組合沒有這支影片的紀錄。</li>';
      return;
    }
    let toolNo = 0;
    r.steps.forEach((s) => {
      const li = document.createElement("li");
      li.className = "step hidden";
      if (s.kind === "tool") {
        toolNo += 1;
        li.innerHTML = toolCard(s, toolNo);
      } else if (s.kind === "final") {
        const rejected = s.violations.length > 0;
        li.classList.add(rejected ? "rejected" : "final");
        li.innerHTML = finalCard(s, rejected);
      } else {
        li.classList.add("badreply");
        li.innerHTML = `<div class="head"><span class="name">回覆格式錯誤</span></div>
          <div class="why">LLM 的回覆不是合法的 JSON，系統要求它重新回覆</div><pre>${esc(s.raw)}</pre>`;
      }
      ol.appendChild(li);
    });
  }

  function argChips(args) {
    if (!args || !Object.keys(args).length) return '<div class="args"><span class="arg">使用預設參數</span></div>';
    const fmt = (k, v) => k === "region" ? `區域：${REGION[v] || v}` : k === "method" ? `演算法：${v}` :
      k === "low_bpm" ? `頻帶下限 ${v}` : k === "high_bpm" ? `頻帶上限 ${v}` : k === "start_s" ? `從 ${v} 秒` :
      k === "end_s" ? `到 ${v} 秒` : k === "win_s" ? `視窗 ${v} 秒` : `${k}: ${v}`;
    return `<div class="args">${Object.entries(args).map(([k, v]) => `<span class="arg">${esc(fmt(k, v))}</span>`).join("")}</div>`;
  }

  function toolCard(s, no) {
    const res = s.result || {};
    let body = "";
    if (s.code === "tool_budget_exhausted") {
      body = '<div class="kv bad">工具呼叫次數已用完，未下結論</div>';
    } else if (res.error) {
      body = `<div class="kv bad">工具回傳錯誤：${esc(res.error)}</div>`;
    } else if (s.tool === "video_info") {
      const flags = (res.quality_flags || []).map((f) => FLAG[f] || f);
      body = `<div class="kv"><span>品質警示：<b class="${flags.length ? "warn" : "ok"}">${flags.length ? esc(flags.join("、")) : "無"}</b></span>
        <span>頭部移動 ${esc(res.median_head_motion_pct)}%</span><span>亮度變化 ${esc(res.median_brightness_fluctuation_pct)}%</span></div>`;
    } else if (s.tool === "scan") {
      const stable = res.stable_pulse_found;
      body = `<div class="kv"><span>${esc(REGION[res.region] || res.region)} · ${esc(res.method)}</span>
          <span>頻帶 ${esc((res.band_bpm || []).join("–"))} BPM</span><span>片段 ${esc((res.segment_s || []).join("–"))} 秒</span></div>
        <div class="kv"><span>心率 <b>${esc(res.median_bpm)}</b> BPM</span><span>訊雜比 <b>${esc(res.median_snr_db)}</b> dB</span>
          <span>穩定比例 <b>${Math.round((res.stable_window_ratio || 0) * 100)}%</b>（${esc(res.n_windows)} 個視窗）</span>
          <span class="${stable ? "ok" : "bad"}"><b>${stable ? "✓ 找到穩定心跳" : "✗ 沒有穩定心跳"}</b></span></div>
        ${res.too_few_windows ? '<div class="kv warn">視窗太少，穩定度不可信</div>' : ""}
        ${res.peak_at_band_edge ? '<div class="kv warn">峰值落在頻帶邊緣，可能是晃動而非心跳</div>' : ""}
        ${spark(res.bpm_per_window, 40, 200, "#5aa9ff")}`;
    } else if (s.tool === "compare_regions") {
      const regs = ["forehead", "left_cheek", "right_cheek", "combined"].filter((r) => (r + "_bpm") in res);
      body = `<div class="kv">${regs.map((r) => `<span>${REGION[r]} <b>${esc(res[r + "_bpm"])}</b>
          <span class="${res[r + "_stable"] ? "ok" : "bad"}">${res[r + "_stable"] ? "✓" : "✗"}</span></span>`).join("")}</div>
        <div class="kv"><span>區域間差距 <b>${esc(res.bpm_spread)}</b> BPM</span>
          <span class="${res.regions_agree ? "ok" : "bad"}"><b>${res.regions_agree ? "✓ 各區域一致" : "✗ 各區域不一致"}</b></span></div>`;
    } else if (s.tool === "disturbance_timeline") {
      body = `<div class="kv"><span>每秒頭部移動（%）</span></div>${spark(res.head_motion_pct_per_second, 0, 10, "#f5b83d")}
        <div class="kv"><span>每秒亮度變化（%）</span></div>${spark(res.brightness_fluctuation_pct_per_second, 0, 5, "#9aa6bb")}`;
    }
    return `<div class="head"><span class="name">${esc(TOOL[s.tool] || s.tool)}</span><span class="no">第 ${no} 次工具呼叫</span></div>
      ${s.why ? `<div class="why">${esc(s.why)}</div>` : ""}${argChips(s.args)}${body}`;
  }

  function finalCard(s, rejected) {
    const a = s.answer || {};
    const head = rejected ? "提出結論，被驗證器退回" : "提出結論，通過驗證";
    const viol = rejected ? `<ul class="viol">${s.violations.map((v) => `<li><b>${esc(v.code)}</b>：${esc(v.message)}</li>`).join("")}</ul>` : "";
    return `<div class="head"><span class="name">${head}</span><span class="no">${esc(VERDICT[a.verdict] || a.verdict || "格式錯誤")}</span></div>
      ${s.why ? `<div class="why">${esc(s.why)}</div>` : ""}
      ${a.explanation ? `<div class="kv"><span>${esc(a.explanation)}</span></div>` : ""}${viol}`;
  }

  function spark(values, lo, hi, color) {
    if (!values || values.length < 2) return "";
    const w = 300, h = 46, pad = 4;
    const pts = values.map((v, i) => {
      const x = pad + (i / (values.length - 1)) * (w - 2 * pad);
      const y = h - pad - (Math.min(Math.max(v, lo), hi) - lo) / (hi - lo) * (h - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return `<svg class="spark" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="趨勢圖">
      <polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2"/></svg>`;
  }

  // ------------------------------------------------------------------ playback
  function reveal(n) {
    const items = [...$("timeline").children];
    state.shown = Math.min(n, items.length);
    items.forEach((li, i) => li.classList.toggle("hidden", i >= state.shown));
    if (items[state.shown - 1]) items[state.shown - 1].scrollIntoView({ block: "nearest", behavior: "smooth" });
    const done = state.shown >= items.length;
    renderVerdict(done);
    renderRegions();
    renderSpectrum(done);
    renderTruth();
  }

  function play() {
    stop();
    $("play").disabled = true;
    reveal(0);
    const total = $("timeline").children.length;
    let i = 0;
    state.timer = setInterval(() => {
      i += 1;
      reveal(i);
      if (i >= total) stop();
    }, 1700);
  }

  function stop() {
    clearInterval(state.timer);
    state.timer = null;
    $("play").disabled = false;
  }

  // ------------------------------------------------------------------ evidence panel
  function renderVerdict(done) {
    const r = run();
    const el = $("verdict");
    if (!done || !r) {
      el.className = "verdict pending";
      el.textContent = r ? "調查中…" : "沒有紀錄";
      return;
    }
    el.className = `verdict ${r.verdict}`;
    const f = r.final || {};
    const parts = [];
    if (r.verdict === "live" && f.bpm != null) parts.push(`心率 ${f.bpm} BPM`);
    if (f.confidence != null) parts.push(`信心 ${Math.round(f.confidence * 100)}%`);
    if (r.verdict === "agent_failed") parts.push("沒有通過驗證的結論，一律不採用");
    parts.push(`${r.n_tool_calls} 次工具呼叫 · ${r.seconds} 秒`);
    el.innerHTML = `${esc(VERDICT[r.verdict] || r.verdict)}<span class="detail">${esc(parts.join(" · "))}</span>`;
  }

  function renderTruth() {
    const el = $("truth");
    const r = run();
    const show = $("reveal").checked && r && state.shown >= $("timeline").children.length;
    el.hidden = !show;
    if (!show) return;
    const truth = D.videos[state.video].truth;
    const right = r.verdict === truth;
    const abstain = r.verdict === "inconclusive" || r.verdict === "agent_failed";
    el.innerHTML = `正確答案：<b>${esc(VERDICT[truth])}</b>
      ${abstain ? '<span class="warn">未下結論</span>' : right ? '<span class="ok">✓ 判對</span>' : '<span class="bad">✗ 判錯</span>'}
      　固定規則：${esc(VERDICT[r.baseline] || "—")}`;
  }

  function spectrumOf(sig, hz) {
    const n = sig.length;
    const m = sig.reduce((a, b) => a + b, 0) / n;
    const xs = sig.map((v, i) => (v - m) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1))));
    const out = [];
    for (let bpm = 42; bpm <= 240; bpm++) {
      const w = 2 * Math.PI * bpm / 60 / hz;
      let re = 0, im = 0;
      for (let i = 0; i < n; i++) { re += xs[i] * Math.cos(w * i); im += xs[i] * Math.sin(w * i); }
      out.push([bpm, re * re + im * im]);
    }
    return out;
  }

  function renderSpectrum(done = state.shown >= $("timeline").children.length) {
    const v = D.videos[state.video];
    const sig = v.signals[state.method];
    const box = $("spectrum");
    if (!sig) { box.innerHTML = `<div class="empty">這支影片沒有 ${esc(state.method)} 訊號</div>`; return; }
    const spec = spectrumOf(sig, v.pulse_hz);
    const max = Math.max(...spec.map((p) => p[1])) || 1;
    const W = 420, H = 170, L = 34, R = 10, T = 12, B = 28;
    const X = (b) => L + (b - 42) / (240 - 42) * (W - L - R);
    const Y = (p) => T + (1 - p / max) * (H - T - B);
    const line = spec.map(([b, p]) => `${X(b).toFixed(1)},${Y(p).toFixed(1)}`).join(" ");
    const peak = spec.reduce((a, b) => (b[1] > a[1] ? b : a));
    const r = run();
    const bpm = done && r && r.verdict === "live" && r.final ? r.final.bpm : null;
    const ticks = [60, 90, 120, 150, 180, 210, 240];
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="心跳頻譜，最高峰在 ${peak[0]} BPM">
      <line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" stroke="#2b3549"/>
      ${ticks.map((t) => `<line x1="${X(t)}" x2="${X(t)}" y1="${T}" y2="${H - B}" stroke="#1e2738"/>
        <text x="${X(t)}" y="${H - B + 16}" fill="#9aa6bb" font-size="11" text-anchor="middle">${t}</text>`).join("")}
      <text x="${W - R}" y="${H - 2}" fill="#9aa6bb" font-size="11" text-anchor="end">BPM</text>
      <polyline points="${line}" fill="none" stroke="#5aa9ff" stroke-width="2"/>
      <circle cx="${X(peak[0])}" cy="${Y(peak[1])}" r="4" fill="#5aa9ff"/>
      <text x="${Math.min(X(peak[0]) + 6, W - 80)}" y="${Y(peak[1]) + 4}" fill="#e8edf6" font-size="12">最高峰 ${peak[0]} BPM</text>
      ${bpm != null ? `<line x1="${X(bpm)}" x2="${X(bpm)}" y1="${T}" y2="${H - B}" stroke="#3ccf8e" stroke-dasharray="4 4"/>
        <text x="${Math.min(X(bpm) + 6, W - 90)}" y="${T + 12}" fill="#3ccf8e" font-size="12">agent 結論 ${bpm} BPM</text>` : ""}
    </svg>`;
  }

  function renderRegions() {
    const r = run();
    const box = $("regions");
    const steps = r ? r.steps.slice(0, state.shown) : [];
    const cmp = [...steps].reverse().find((s) => s.kind === "tool" && s.tool === "compare_regions" && s.result && !s.result.error);
    if (!cmp) { box.innerHTML = '<div class="empty">agent 尚未比較各區域</div>'; return; }
    const res = cmp.result;
    const regs = ["forehead", "left_cheek", "right_cheek", "combined"].filter((k) => (k + "_bpm") in res);
    const W = 420, rowH = 30, L = 76, R = 70, H = regs.length * rowH + 30;
    const X = (b) => L + (Math.min(Math.max(b, 42), 240) - 42) / (240 - 42) * (W - L - R);
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="各區域心率，差距 ${res.bpm_spread} BPM">
      ${regs.map((k, i) => {
        const y = 14 + i * rowH, b = res[k + "_bpm"], ok = res[k + "_stable"];
        return `<text x="${L - 8}" y="${y + 4}" fill="#e8edf6" font-size="12" text-anchor="end">${REGION[k]}</text>
          <line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" stroke="#2b3549"/>
          <circle cx="${X(b)}" cy="${y}" r="7" fill="${ok ? "#3ccf8e" : "none"}" stroke="${ok ? "#3ccf8e" : "#ff6b6b"}" stroke-width="2"/>
          <text x="${W - R + 8}" y="${y + 4}" fill="#9aa6bb" font-size="12">${b} BPM</text>`;
      }).join("")}
      <text x="${L}" y="${H - 6}" fill="${res.regions_agree ? "#3ccf8e" : "#ff6b6b"}" font-size="12">
        ${res.regions_agree ? "各區域一致" : "各區域不一致"}（差距 ${res.bpm_spread} BPM）· 實心＝找到穩定心跳</text>
    </svg>`;
  }

  // ------------------------------------------------------------------ results table
  function renderTable() {
    const names = Object.keys(D.videos);
    const cards = [];
    const baseCorrect = names.filter((n) => {
      const any = D.combos.length ? D.runs[D.combos[0].key][n] : null;
      return any && any.baseline === D.videos[n].truth;
    }).length;
    cards.push(`<div class="card"><h4>固定規則（對照）</h4><div class="big">${baseCorrect}/${names.length}</div>
      <div class="row">每支都下結論，不會說「無法判定」</div></div>`);
    D.combos.forEach((c) => {
      const s = D.summaries[c.key] || {};
      const decided = (s.n_videos || 0) - (s.inconclusive || 0) - (s.failed || 0);
      cards.push(`<div class="card"><h4>${esc(modelName(c.model))} · ${esc(modeName(c.mode))}</h4>
        <div class="big">${s.correct ?? "—"}/${s.n_videos ?? names.length}</div>
        <div class="row">假臉判真 <b class="${s.false_accept ? "bad" : "ok"}">${s.false_accept ?? "—"}</b> ·
          真人判假 ${s.false_reject ?? "—"} · 下了結論的準確率 ${decided ? Math.round(100 * s.correct / decided) + "%" : "—"}</div></div>`);
    });
    $("summary").innerHTML = cards.join("");

    const head = `<tr><th>影片</th><th>正確答案</th><th>固定規則</th>${D.combos.map((c) =>
      `<th>${esc(modelName(c.model))}<br><small>${c.mode === "free" ? "預設" : "嚴格"}</small></th>`).join("")}</tr>`;
    const chip = (verdict, truth, combo, name) => {
      const cls = verdict === truth ? "right" : (verdict === "live" || verdict === "not_live") ? "wrong" : "";
      return `<span class="chip ${verdict} ${cls}" data-combo="${combo || ""}" data-video="${esc(name)}">${esc(VERDICT[verdict] || "—")}</span>`;
    };
    let rows = "";
    CATS.forEach(([cat, label]) => {
      const vs = names.filter((n) => D.videos[n].category === cat).sort();
      if (!vs.length) return;
      rows += `<tr class="grouphead"><td colspan="${3 + D.combos.length}">${label}（${vs.length}）</td></tr>`;
      vs.forEach((n) => {
        const truth = D.videos[n].truth;
        const any = D.combos.length ? D.runs[D.combos[0].key][n] : null;
        rows += `<tr><td>${esc(n)}</td><td>${esc(VERDICT[truth])}</td><td>${any ? chip(any.baseline, truth, "", n) : "—"}</td>
          ${D.combos.map((c) => { const r = D.runs[c.key][n]; return `<td>${r ? chip(r.verdict, truth, c.key, n) : "—"}</td>`; }).join("")}</tr>`;
      });
    });
    $("matrix").innerHTML = head + rows;
    $("matrix").onclick = (e) => {
      const t = e.target.closest(".chip");
      if (!t || !t.dataset.combo) return;
      showView("case");
      select(t.dataset.combo, t.dataset.video);
    };
  }

  init();
})();
