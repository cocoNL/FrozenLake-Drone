/* ==========================================================================
   FrozenLake-Drone Ground Control Station Frontend Logic
   100% Offline, Pure Vanilla JS + HTML5 Canvas + SSE
   ========================================================================== */

(() => {
  "use strict";

  // -------------------- Constants & Semantic Maps --------------------
  const ACTION_META = [
    { id: 0, arrow: "←", en: "LEFT", zh: "左", dr: 0, dc: -1 },
    { id: 1, arrow: "↓", en: "DOWN", zh: "下", dr: 1, dc: 0 },
    { id: 2, arrow: "→", en: "RIGHT", zh: "右", dr: 0, dc: 1 },
    { id: 3, arrow: "↑", en: "UP", zh: "上", dr: -1, dc: 0 },
  ];

  const BODY_LABELS = {
    forward: "机身前飞",
    back: "机身后飞",
    left: "机身左移",
    right: "机身右移",
    hold: "原地悬停",
  };

  const HEADING_LABELS = {
    course_pdf_pilot_view: "飞手视角 (↓前飞 / →右移)",
    facing_up: "朝向地图上方 (↑前飞)",
    facing_down: "朝向地图下方 (↓前飞 / ←右移)",
    facing_right: "朝向地图右侧 (→前飞)",
    facing_left: "朝向地图左侧 (←前飞)",
  };

  const OUTCOME_META = {
    idle: { label: "待加载任务", cls: "outcome-idle" },
    ready: { label: "已就绪 · 待起飞", cls: "outcome-idle" },
    running: { label: "飞行执行中", cls: "outcome-running" },
    paused: { label: "已暂停 · 需核对", cls: "outcome-paused" },
    goal: { label: "抵达目标 GOAL", cls: "outcome-goal" },
    hole: { label: "坠入冰洞 HOLE", cls: "outcome-hole" },
    timeout: { label: "步数超限 TIMEOUT", cls: "outcome-timeout" },
    aborted: { label: "已安全中止 ABORTED", cls: "outcome-aborted" },
  };

  const POSITION_SOURCE_SHORT = {
    start: "起点初始化",
    dead_reckoning: "估计位置(轨迹推算)",
    apriltag_verified: "AprilTag 核对一致",
    apriltag_mismatch: "AprilTag 冲突(暂停)",
    operator_confirmed: "人工确认",
    uncertain: "位置不确定(已暂停)",
  };

  const FAULT_LABELS = {
    timeout: "动作超时 (timeout)",
    failed_mid_flight: "飞行中失败 (failed_mid_flight)",
    failed_before_send: "发送前失败 (failed_before_send)",
    aborted: "动作中止 (aborted)",
    apriltag_mismatch: "AprilTag 冲突 (apriltag_mismatch)",
  };

  // -------------------- Application State --------------------
  const state = {
    tab: "console", // "console" | "replay" | "editor"
    theme: "dark", // "dark" | "light"
    demoHud: false,
    viewMode: "gym", // "gym" (0,0 top-left) | "pilot" (0,0 bottom-left, forward up)
    showPolicy: true,
    showValues: false,

    catalog: {
      maps: [],
      models: [],
      arena: null,
      heading_presets: [],
      saved_episodes: [],
    },
    serverState: null, // latest /api/state payload
    sse: null,
    sseRetryMs: 1000,
    sseTimer: null,

    // Smooth Drone Animation on Canvas
    anim: {
      curR: 0,
      curC: 0,
      targetR: 0,
      targetC: 0,
      initialized: false,
      rotorAngle: 0,
      lastTs: 0,
    },

    // Replay State
    replay: {
      filename: null,
      record: null,
      frame: 0,
      playing: false,
      timer: null,
      speedMs: 650,
    },

    // Map Editor State
    editor: {
      rows: 4,
      cols: 4,
      grid: [
        ["S", "F", "F", "F"],
        ["F", "H", "F", "H"],
        ["F", "F", "F", "H"],
        ["H", "F", "F", "G"],
      ],
      useWeights: false,
      weights: [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
      ],
      brush: "cycle",
    },
  };

  // -------------------- DOM Helper --------------------
  const $ = (id) => document.getElementById(id);

  function showToast(msg, type = "info", duration = 3400) {
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast toast-${type}`;
    el.textContent = msg;
    container.appendChild(el);
    window.setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s";
      window.setTimeout(() => el.remove(), 260);
    }, duration);
  }

  async function apiRequest(url, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json" },
      ...options,
    };
    const resp = await fetch(url, opts);
    let data = {};
    try {
      data = await resp.json();
    } catch {
      data = {};
    }
    if (!resp.ok) {
      const errMsg = data.error || data.message || `HTTP ${resp.status}`;
      throw new Error(errMsg);
    }
    return data;
  }

  // -------------------- Theme, HUD & Tab Controls --------------------
  function setTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    $("theme-icon").textContent = theme === "dark" ? "☀" : "🌙";
    $("theme-label").textContent = theme === "dark" ? "投影亮色" : "深海暗色";
  }

  function setDemoHud(enabled) {
    state.demoHud = enabled;
    document.body.classList.toggle("demo-hud", enabled);
    $("btn-demo-hud").classList.toggle("active", enabled);
    $("hud-label").textContent = enabled ? "退出录像" : "录像大字";
    requestCanvasResize();
  }

  function setTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    const isEditor = tab === "editor";
    const isReplay = tab === "replay";
    $("workspace-main").classList.toggle("hidden", isEditor);
    $("workspace-editor").classList.toggle("hidden", !isEditor);
    $("sidebar-console").classList.toggle("hidden", isReplay);
    $("sidebar-replay").classList.toggle("hidden", !isReplay);
    $("replay-toolbar").classList.toggle("hidden", !isReplay);

    if (!isReplay && state.replay.playing) {
      stopReplayPlayback();
    }
    if (isReplay) {
      refreshCatalogOnly().then(() => renderReplayEpisodeList());
    }
    if (!isEditor) {
      requestCanvasResize();
      renderAll();
    } else {
      renderEditorGrid();
    }
  }

  // -------------------- Catalog & Form Population --------------------
  function getSelectedMapObj() {
    const name = $("sel-map").value;
    return state.catalog.maps.find((m) => m.name === name) || state.catalog.maps[0] || null;
  }

  function populateHeadingPresets() {
    const sel = $("sel-heading");
    const prev = sel.value;
    sel.innerHTML = "";
    const raw = state.catalog.heading_presets;
    const keys = Array.isArray(raw)
      ? raw
      : raw && typeof raw === "object"
        ? Object.keys(raw)
        : Object.keys(HEADING_LABELS);
    const list = keys.length ? keys : Object.keys(HEADING_LABELS);
    list.forEach((key) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = HEADING_LABELS[key] || key;
      sel.appendChild(opt);
    });
    const defaultPreset =
      prev && list.includes(prev)
        ? prev
        : state.catalog.arena?.heading_preset || "course_pdf_pilot_view";
    if (list.includes(defaultPreset)) {
      sel.value = defaultPreset;
    }
  }

  function populateMapSelect() {
    const sel = $("sel-map");
    const prev = sel.value;
    sel.innerHTML = "";
    state.catalog.maps.forEach((m) => {
      const rows = m.rows || (m.grid ? m.grid.length : 0);
      const cols = m.cols || (m.grid && m.grid[0] ? m.grid[0].length : 0);
      const weightedTag = m.cell_weights ? " · 加权" : "";
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = `${m.display_name || m.name} (${rows}×${cols}${weightedTag})`;
      sel.appendChild(opt);
    });
    if (prev && state.catalog.maps.some((m) => m.name === prev)) {
      sel.value = prev;
    } else if (state.serverState?.snapshot?.map?.name) {
      sel.value = state.serverState.snapshot.map.name;
    }
    updateModelSelectOptions();
  }

  function formatModelOptionText(m, matched) {
    const evalInfo = m.evaluation;
    let perf = "";
    if (evalInfo && typeof evalInfo.success_rate === "number") {
      const sr = (evalInfo.success_rate * 100).toFixed(1);
      const steps =
        typeof evalInfo.mean_steps_success_only === "number"
          ? ` / ${evalInfo.mean_steps_success_only.toFixed(1)}步`
          : "";
      perf = ` · 成功率${sr}%${steps}`;
    }
    const prefix = matched ? "★ " : "";
    const algo = m.algorithm || "q_learning";
    const mapName = m.map?.name || "?";
    return `${prefix}${algo} | ${mapName} | ${m.mode}${perf}`;
  }

  function updateModelSelectOptions() {
    const sel = $("sel-model");
    const prev = sel.value || "auto";
    const mapName = $("sel-map").value;
    const mode = $("sel-mode").value;
    const bp = $("sel-boundary").value;

    sel.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "auto";
    autoOpt.textContent = "auto · 自动匹配当前地图与模式最佳模型";
    sel.appendChild(autoOpt);

    const exact = [];
    const others = [];
    (state.catalog.models || []).forEach((m) => {
      const sameMap = m.map?.name === mapName;
      const sameMode = m.mode === mode;
      const sameBp = !m.boundary_policy || m.boundary_policy === bp;
      if (sameMap && sameMode && sameBp) {
        exact.push(m);
      } else {
        others.push(m);
      }
    });

    if (exact.length) {
      const grp = document.createElement("optgroup");
      grp.label = `匹配当前配置 (${exact.length})`;
      exact.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.model_id;
        opt.textContent = formatModelOptionText(m, true);
        grp.appendChild(opt);
      });
      sel.appendChild(grp);
    }

    if (others.length) {
      const grp = document.createElement("optgroup");
      grp.label = `其他模型 (${others.length})`;
      others.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.model_id;
        opt.textContent = formatModelOptionText(m, false);
        grp.appendChild(opt);
      });
      sel.appendChild(grp);
    }

    const exists = Array.from(sel.options).some((o) => o.value === prev);
    sel.value = exists ? prev : "auto";
    updateModelSummary();
  }

  function updateModelSummary() {
    const selVal = $("sel-model").value;
    const hint = $("model-summary");
    if (selVal === "auto") {
      const mapName = $("sel-map").value;
      const mode = $("sel-mode").value;
      const bp = $("sel-boundary").value;
      const algoRank = { q_learning: 0, double_q: 1, sarsa: 2, value_iteration: 3 };
      const exactMatches = (state.catalog.models || [])
        .filter((m) => m.map?.name === mapName && m.mode === mode && (!m.boundary_policy || m.boundary_policy === bp))
        .sort((a, b) => (algoRank[a.algorithm] ?? 99) - (algoRank[b.algorithm] ?? 99));
      const match = exactMatches[0] || (state.catalog.models || [])
        .filter((m) => m.map?.name === mapName && m.mode === mode)
        .sort((a, b) => (algoRank[a.algorithm] ?? 99) - (algoRank[b.algorithm] ?? 99))[0];
      if (match) {
        const sr = match.evaluation?.success_rate;
        const srStr = typeof sr === "number" ? `，评估成功率 ${(sr * 100).toFixed(1)}%` : "";
        hint.textContent = `自动匹配：${match.algorithm} (${match.model_id})${srStr}`;
      } else {
        hint.textContent = "自动模式：将匹配后端最相近或现算最优策略";
      }
      return;
    }
    const model = (state.catalog.models || []).find((m) => m.model_id === selVal);
    if (!model) {
      hint.textContent = `已选模型：${selVal}`;
      return;
    }
    const sr = model.evaluation?.success_rate;
    const steps = model.evaluation?.mean_steps_success_only;
    const parts = [`算法: ${model.algorithm}`, `模式: ${model.mode}`];
    if (model.boundary_policy) parts.push(`边界: ${model.boundary_policy}`);
    if (typeof sr === "number") parts.push(`成功率: ${(sr * 100).toFixed(1)}%`);
    if (typeof steps === "number") parts.push(`均值: ${steps.toFixed(1)}步`);
    hint.textContent = parts.join(" · ");
  }

  async function refreshCatalogOnly() {
    try {
      const data = await apiRequest("/api/catalog");
      state.catalog = {
        maps: data.maps || [],
        models: data.models || [],
        arena: data.arena || null,
        heading_presets: data.heading_presets || [],
        saved_episodes: data.saved_episodes || [],
      };
      populateMapSelect();
      populateHeadingPresets();
      renderReplayEpisodeList();
    } catch (err) {
      showToast(`获取目录失败：${err.message}`, "err");
    }
  }

  async function fetchInitialState() {
    try {
      const data = await apiRequest("/api/state");
      applyServerState(data, true);
    } catch (err) {
      showToast(`获取初始状态失败：${err.message}`, "err");
    }
  }

  // -------------------- SSE Realtime Stream --------------------
  function setSseStatus(status, label) {
    const badge = $("sse-badge");
    badge.className = `status-pill badge-${status}`;
    $("sse-badge-text").textContent = label;
  }

  function connectSSE() {
    if (state.sse) {
      try {
        state.sse.close();
      } catch {
        // ignore
      }
      state.sse = null;
    }
    setSseStatus("connecting", "连接 SSE...");

    const es = new EventSource("/api/events");
    state.sse = es;

    es.onopen = () => {
      state.sseRetryMs = 1000;
      setSseStatus("online", "SSE 实时同步");
    };

    const handlePayload = (evt) => {
      try {
        const parsed = JSON.parse(evt.data);
        applyServerState(parsed, false);
      } catch {
        // ignore malformed heartbeat
      }
    };

    es.addEventListener("state", handlePayload);
    es.onmessage = handlePayload;

    es.onerror = () => {
      setSseStatus("offline", "SSE 断开 · 重连中");
      try {
        es.close();
      } catch {
        // ignore
      }
      state.sse = null;
      if (state.sseTimer) window.clearTimeout(state.sseTimer);
      state.sseTimer = window.setTimeout(() => {
        connectSSE();
      }, state.sseRetryMs);
      state.sseRetryMs = Math.min(state.sseRetryMs * 1.6, 6000);
    };
  }

  // -------------------- Server State Sync --------------------
  function applyServerState(payload, syncFormControls) {
    state.serverState = payload;

    const snap = payload?.snapshot;
    if (snap && snap.current_pos) {
      const [r, c] = snap.current_pos;
      if (!state.anim.initialized || snap.step_count === 0) {
        state.anim.curR = r;
        state.anim.curC = c;
        state.anim.initialized = true;
      }
      state.anim.targetR = r;
      state.anim.targetC = c;
    }

    if (syncFormControls && snap) {
      if (snap.map?.name && state.catalog.maps.some((m) => m.name === snap.map.name)) {
        $("sel-map").value = snap.map.name;
      }
      if (snap.mode) $("sel-mode").value = snap.mode;
      if (snap.boundary_policy) $("sel-boundary").value = snap.boundary_policy;
      updateModelSelectOptions();
      if (snap.model_id && Array.from($("sel-model").options).some((o) => o.value === snap.model_id)) {
        $("sel-model").value = snap.model_id;
        updateModelSummary();
      }
      if (snap.seed !== null && snap.seed !== undefined) {
        $("inp-seed").value = snap.seed;
      }
      if (snap.arena?.heading_preset) {
        $("sel-heading").value = snap.arena.heading_preset;
      }
      if (snap.arena?.apriltag && typeof snap.arena.apriltag.enabled === "boolean") {
        $("chk-apriltag").checked = snap.arena.apriltag.enabled;
      }
      if (typeof payload.step_interval_sec === "number") {
        $("rng-interval").value = payload.step_interval_sec.toFixed(2);
        $("interval-val").textContent = `${payload.step_interval_sec.toFixed(2)} s`;
      }
    }

    renderAll();
  }

  // -------------------- Active Data Abstraction (Live vs Replay) --------------------
  function getDisplayContext() {
    if (state.tab === "replay" && state.replay.record) {
      const rec = state.replay.record;
      const frame = Math.max(0, Math.min(state.replay.frame, (rec.steps || []).length));
      const stepsSlice = (rec.steps || []).slice(0, frame);
      const lastStep = stepsSlice.length ? stepsSlice[stepsSlice.length - 1] : null;
      const traj = rec.trajectory && rec.trajectory.length
        ? rec.trajectory.slice(0, Math.min(frame + 1, rec.trajectory.length))
        : [];
      const startPos = findStartPos(rec.grid || []);
      const curPos = lastStep
        ? lastStep.next_pos
        : traj.length
          ? traj[traj.length - 1]
          : startPos;

      const slipCount = stepsSlice.filter((s) => s.slipped).length;
      const blockCount = stepsSlice.filter((s) => s.boundary_blocked).length;
      const catalogMap = state.catalog.maps.find((m) => m.name === rec.map_name);

      return {
        isReplay: true,
        map: {
          name: rec.map_name,
          display_name: catalogMap?.display_name || rec.map_name,
          grid: rec.grid || [],
          cell_weights: catalogMap?.cell_weights || null,
          tag_map: catalogMap?.tag_map || {},
        },
        map_hash: rec.map_hash || "--",
        mode: rec.mode || "deterministic",
        boundary_policy: rec.boundary_policy || "stay_in_place",
        algorithm: rec.algorithm || "q_learning",
        model_id: rec.model_id || "--",
        backend: rec.backend || "replay",
        outcome: frame >= (rec.steps || []).length ? rec.outcome : "running",
        step_count: frame,
        max_steps: (rec.steps || []).length,
        slip_count: slipCount,
        boundary_block_count: blockCount,
        cumulative_reward: lastStep ? lastStep.cumulative_reward : 0,
        current_pos: curPos,
        position_source: lastStep ? lastStep.position_source : "start",
        position_source_label: POSITION_SOURCE_SHORT[lastStep?.position_source || "start"] || "回放帧",
        position_uncertain: Boolean(lastStep?.position_uncertain),
        paused_reason: null,
        pending_expected_pos: null,
        pending_apriltag_pos: null,
        trajectory: traj,
        steps: stepsSlice,
        last_step: lastStep,
        greedy_policy: null,
        state_values: null,
        telemetry: null,
        vision: null,
        in_air: frame > 0 && frame < (rec.steps || []).length,
        arena: state.catalog.arena,
      };
    }

    const snap = state.serverState?.snapshot;
    if (snap) {
      return { isReplay: false, ...snap };
    }

    // Preview currently selected map before first load
    const selMap = getSelectedMapObj();
    if (selMap) {
      const startPos = findStartPos(selMap.grid || []);
      return {
        isReplay: false,
        isPreview: true,
        map: selMap,
        map_hash: selMap.hash || "--",
        mode: $("sel-mode").value,
        boundary_policy: $("sel-boundary").value,
        algorithm: "待加载",
        model_id: null,
        backend: "MockDroneController",
        outcome: "idle",
        step_count: 0,
        max_steps: selMap.rows > 4 ? 200 : 100,
        slip_count: 0,
        boundary_block_count: 0,
        cumulative_reward: 0,
        current_pos: startPos,
        position_source: "start",
        position_source_label: "未初始化",
        position_uncertain: false,
        paused_reason: null,
        pending_expected_pos: null,
        pending_apriltag_pos: null,
        trajectory: [startPos],
        steps: [],
        last_step: null,
        greedy_policy: null,
        state_values: null,
        telemetry: null,
        vision: null,
        in_air: false,
        arena: state.catalog.arena,
      };
    }

    return null;
  }

  function findStartPos(grid) {
    for (let r = 0; r < grid.length; r++) {
      for (let c = 0; c < grid[r].length; c++) {
        if (grid[r][c] === "S") return [r, c];
      }
    }
    return [0, 0];
  }

  // -------------------- UI Rendering --------------------
  function renderAll() {
    const ctxData = getDisplayContext();
    renderHeaderAndWarnings(ctxData);
    renderControlButtons(ctxData);
    renderFaultDrawer();
    renderDecisionHud(ctxData);
    renderPausePanel(ctxData);
    renderMetricsAndTelemetry(ctxData);
    renderStepLog(ctxData);
    renderCanvas(ctxData);
  }

  function renderHeaderAndWarnings(d) {
    const srv = state.serverState;
    // Backend safety banner
    const backend = d?.backend || "MockDroneController";
    const isMock = /mock|sim|offline|replay/i.test(backend);
    const bBadge = $("backend-badge");
    bBadge.className = `status-pill ${isMock ? "badge-safe" : "badge-real"}`;
    $("backend-badge-text").textContent = isMock
      ? `模拟设备 ${backend} · 离线安全模式`
      : `实机连接 ${backend} · 注意飞行安全`;

    // Outcome pill
    let outKey = d?.outcome || "idle";
    if (!d?.isReplay && !d?.isPreview && outKey === "running" && d?.initialized === false) {
      outKey = "ready";
    }
    const outMeta = OUTCOME_META[outKey] || OUTCOME_META.idle;
    const outEl = $("outcome-badge");
    outEl.className = `outcome-pill ${outMeta.cls}`;
    outEl.textContent = d?.isReplay ? `回放 · ${outMeta.label}` : outMeta.label;

    // Compatibility warnings
    const warns = srv?.compatibility_warnings || [];
    const warnBar = $("compat-warning-bar");
    if (warns.length && state.tab === "console") {
      warnBar.classList.remove("hidden");
      $("compat-warning-text").textContent = warns.join(" ｜ ");
    } else {
      warnBar.classList.add("hidden");
    }

    // Stage header chips
    $("stage-map-name").textContent = d?.map?.display_name || d?.map?.name || "未加载地图";
    $("map-hash-chip").textContent = d?.map_hash ? `#${String(d.map_hash).slice(0, 8)}` : "--";
    const modeChip = $("stage-mode-chip");
    const isSto = d?.mode === "stochastic";
    modeChip.className = `mode-chip ${isSto ? "mode-sto" : "mode-det"}`;
    modeChip.textContent = isSto ? "Stochastic 随机偏移" : "Deterministic 确定性";
    $("stage-algo-chip").textContent = d?.algorithm ? `${d.algorithm}` : "--";
  }

  function renderControlButtons(d) {
    const srv = state.serverState;
    const runningAuto = Boolean(srv?.running_auto);
    const snap = srv?.snapshot;
    const hasMission = Boolean(snap);
    const outcome = snap?.outcome || "idle";
    const isTerminal = outcome === "goal" || outcome === "hole" || outcome === "timeout" || outcome === "aborted";
    const canStep = hasMission && outcome === "running" && !runningAuto;
    const canStart = hasMission && (outcome === "running" || isTerminal) && !runningAuto;
    const canPause = runningAuto;
    const canAbort = hasMission && Boolean(snap?.initialized) && (outcome === "running" || outcome === "paused" || Boolean(snap?.in_air));

    const runInd = $("running-indicator");
    runInd.className = `status-tag ${runningAuto ? "tag-auto" : "tag-idle"}`;
    runInd.textContent = runningAuto
      ? "自动运行中"
      : outcome === "paused"
        ? "安全暂停"
        : !hasMission
          ? "未加载"
          : isTerminal
            ? "本轮已结束"
            : snap.initialized
              ? "在空待步进"
              : "已就绪";

    $("btn-start").disabled = !canStart;
    $("btn-pause").disabled = !canPause;
    $("btn-step").disabled = !canStep;
    $("btn-reset").disabled = !hasMission;
    $("btn-abort").disabled = !canAbort;
    $("btn-save-ep").disabled = !hasMission || (snap?.step_count ?? 0) === 0;

    // HUD mirror buttons
    $("hud-btn-start").disabled = !canStart;
    $("hud-btn-pause").disabled = !canPause;
    $("hud-btn-step").disabled = !canStep;
    $("hud-btn-reset").disabled = !hasMission;
    $("hud-btn-abort").disabled = !canAbort;
  }

  function renderFaultDrawer() {
    const pf = state.serverState?.pending_fault;
    const dot = $("fault-armed-dot");
    const banner = $("pending-fault-banner");
    if (pf && pf.fault_type) {
      dot.classList.remove("hidden");
      banner.classList.remove("hidden");
      const label = FAULT_LABELS[pf.fault_type] || pf.fault_type;
      banner.textContent = `⚡ 已预约下一步异常：${label}${pf.message ? ` (${pf.message})` : ""}`;
    } else {
      dot.classList.add("hidden");
      banner.classList.add("hidden");
    }
  }

  function renderDecisionHud(d) {
    const step = d?.last_step;
    $("decision-step-chip").textContent = `Step ${d?.step_count ?? 0}`;

    const alertEl = $("decision-alert");
    alertEl.className = "decision-alert hidden";

    if (d?.outcome === "goal") {
      alertEl.className = "decision-alert alert-goal";
      alertEl.textContent = "🏆 已抵达目标格 G · 任务成功并安全降落！";
    } else if (d?.outcome === "hole") {
      alertEl.className = "decision-alert alert-hole";
      alertEl.textContent = "☠ 坠入冰洞 H · 已触发安全降落保护";
    } else if (step?.slipped && step?.boundary_blocked) {
      alertEl.className = "decision-alert alert-slip";
      alertEl.textContent = "⚡ 随机偏移且触及边界 · 原地悬停（未发送越界指令）";
    } else if (step?.slipped) {
      alertEl.className = "decision-alert alert-slip";
      alertEl.textContent = "⚡ 发生随机偏移 · 策略将在新格重新决策！";
    } else if (step?.boundary_blocked) {
      alertEl.className = "decision-alert alert-block";
      alertEl.textContent = "🧱 触及边界 · 原地悬停（未发送越界指令）";
    }

    const actualBox = $("dec-actual-box");
    actualBox.classList.toggle("slipped", Boolean(step?.slipped));

    if (!step) {
      $("dec-intended-val").textContent = "--";
      $("dec-intended-sub").textContent = "等待策略决策";
      $("dec-actual-val").textContent = "--";
      $("dec-actual-sub").textContent = "等待动作执行";
      $("dec-body-val").textContent = "--";
      $("dec-body-sub").textContent = "dir=--";
    } else {
      const intA = ACTION_META[step.intended_action] || { arrow: "?", en: step.intended_action_name || "?" };
      const exeA = ACTION_META[step.executed_action] || { arrow: "?", en: step.executed_action_name || "?" };
      $("dec-intended-val").textContent = `${intA.arrow} ${intA.en}`;
      $("dec-intended-sub").textContent = `a=${step.intended_action} · (${step.prev_pos[0]},${step.prev_pos[1]})`;

      if (step.boundary_blocked) {
        $("dec-actual-val").textContent = "🧱 悬停";
        $("dec-actual-sub").textContent = `${exeA.arrow}${exeA.en} 触界`;
      } else {
        $("dec-actual-val").textContent = `${exeA.arrow} ${exeA.en}`;
        $("dec-actual-sub").textContent = step.slipped
          ? `⚡偏移→(${step.next_pos[0]},${step.next_pos[1]})`
          : `→(${step.next_pos[0]},${step.next_pos[1]})`;
      }

      const bodyText = BODY_LABELS[step.body_direction] || step.body_direction || "原地悬停";
      $("dec-body-val").textContent = bodyText;
      $("dec-body-sub").textContent =
        step.protocol_dir !== null && step.protocol_dir !== undefined
          ? `dir=${step.protocol_dir} · ${step.elapsed_sec}s`
          : "无移动指令";
    }

    renderQValueBars(step);
  }

  function renderQValueBars(step) {
    const container = $("qbars-list");
    const qVals = step?.q_values;
    $("qbars-state-label").textContent = step ? `s=${step.prev_state} (${step.prev_pos[0]},${step.prev_pos[1]})` : "s=--";

    if (!Array.isArray(qVals) || qVals.length !== 4) {
      container.innerHTML = ACTION_META.map(
        (a) => `
        <div class="qbar-row">
          <span class="qbar-label">${a.arrow} ${a.en} (${a.id})</span>
          <div class="qbar-track"><div class="qbar-fill" style="width:0%"></div></div>
          <span class="qbar-num">--</span>
        </div>`
      ).join("");
      return;
    }

    const maxAbs = Math.max(...qVals.map((v) => Math.abs(v)), 0.0001);
    const bestVal = Math.max(...qVals);
    const intended = step.intended_action;

    container.innerHTML = ACTION_META.map((a, idx) => {
      const v = Number(qVals[idx] || 0);
      const pct = Math.min(100, Math.max(2, (Math.abs(v) / maxAbs) * 100));
      const isBest = idx === intended || (Math.abs(v - bestVal) < 1e-6 && bestVal !== 0);
      const isNeg = v < 0;
      return `
        <div class="qbar-row ${isBest ? "is-best" : ""} ${isNeg ? "is-neg" : ""}">
          <span class="qbar-label">${a.arrow} ${a.en} (${a.id})</span>
          <div class="qbar-track"><div class="qbar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="qbar-num">${v.toFixed(4)}</span>
        </div>`;
    }).join("");
  }

  function renderPausePanel(d) {
    const panel = $("pause-panel");
    const shouldShow = !d?.isReplay && d?.outcome === "paused" && Boolean(d?.paused_reason);
    panel.classList.toggle("hidden", !shouldShow);
    if (!shouldShow) return;

    $("pause-reason-text").textContent = d.paused_reason;
    const cur = d.current_pos || [0, 0];
    const exp = d.pending_expected_pos;
    const tag = d.pending_apriltag_pos;

    $("pause-cur-pos").textContent = `(${cur[0]}, ${cur[1]})`;
    $("pause-exp-pos").textContent = exp ? `(${exp[0]}, ${exp[1]})` : "无变化";

    const tagBox = $("pause-tag-box");
    if (tag) {
      tagBox.classList.remove("hidden");
      $("pause-tag-pos").textContent = `(${tag[0]}, ${tag[1]})`;
    } else {
      tagBox.classList.add("hidden");
    }

    // Populate quick buttons (only update if pause reason/positions changed so user typing isn't overwritten)
    const sig = `${d.episode_id}|${d.step_count}|${cur}|${exp}|${tag}`;
    if (panel.dataset.sig !== sig) {
      panel.dataset.sig = sig;
      const defaultPos = exp || cur;
      $("inp-confirm-r").value = defaultPos[0];
      $("inp-confirm-c").value = defaultPos[1];
      $("inp-confirm-note").value = "";

      const quickWrap = $("pause-quick-btns");
      quickWrap.innerHTML = "";
      const addQuick = (label, pos, note) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn btn-outline btn-sm";
        b.textContent = label;
        b.onclick = () => confirmPositionAction(pos[0], pos[1], note);
        quickWrap.appendChild(b);
      };

      addQuick(`确认留在原格 (${cur[0]},${cur[1]})`, cur, "人工确认留在原格");
      if (exp && (exp[0] !== cur[0] || exp[1] !== cur[1])) {
        addQuick(`确认已到目标格 (${exp[0]},${exp[1]})`, exp, "人工确认到达预期目标格");
      }
      if (tag) {
        addQuick(`确认在 AprilTag 格 (${tag[0]},${tag[1]})`, tag, "人工确认采纳 AprilTag 格点");
      }
    }
  }

  function renderMetricsAndTelemetry(d) {
    $("kpi-steps").textContent = `${d?.step_count ?? 0} / ${d?.max_steps ?? "--"}`;
    $("kpi-slips").textContent = String(d?.slip_count ?? 0);
    $("kpi-blocks").textContent = String(d?.boundary_block_count ?? 0);
    const rew = typeof d?.cumulative_reward === "number" ? d.cumulative_reward : 0;
    $("kpi-reward").textContent = rew.toFixed(2);

    const src = d?.position_source || "start";
    const srcPill = $("pos-source-pill");
    srcPill.className = `pos-source-pill src-${src}`;
    srcPill.textContent = d?.position_source_label || POSITION_SOURCE_SHORT[src] || src;

    const pos = d?.current_pos || [0, 0];
    $("telem-pos").textContent = `格点: (${pos[0]},${pos[1]})`;
    $("telem-air").textContent = d?.in_air ? "✈ 在空悬停" : "⬇ 地面待命";

    const telem = d?.telemetry;
    $("telem-bat").textContent =
      telem && typeof telem.battery_v === "number" ? `电量: ${telem.battery_v.toFixed(2)}V` : "电量: --";
    $("telem-alt").textContent =
      telem && typeof telem.altitude_cm === "number" ? `高度: ${Math.round(telem.altitude_cm)}cm` : "高度: --";

    const vis = d?.vision;
    if (vis && vis.apriltag_detected) {
      $("telem-tag").textContent = `Tag: #${vis.tag_id}`;
    } else {
      $("telem-tag").textContent = "Tag: 未检出";
    }
  }

  function renderStepLog(d) {
    const steps = d?.steps || [];
    $("log-count-chip").textContent = `${steps.length} 条`;
    const tbody = $("step-log-body");
    if (!steps.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">尚无执行记录</td></tr>`;
      return;
    }

    const html = steps
      .map((s, idx) => {
        const iA = ACTION_META[s.intended_action]?.arrow || "?";
        const eA = ACTION_META[s.executed_action]?.arrow || "?";
        const body = (BODY_LABELS[s.body_direction] || s.body_direction || "").replace("机身", "");
        let rowCls = "";
        let evtBadge = `<span class="evt-tag evt-ok">正常</span>`;
        if (s.paused_reason || s.action_status === "timeout" || s.action_status === "failed" || s.action_status === "aborted") {
          rowCls = "row-paused";
          evtBadge = `<span class="evt-tag evt-err">${s.action_status}</span>`;
        } else if (s.slipped) {
          rowCls = "row-slip";
          evtBadge = `<span class="evt-tag evt-slip">⚡偏移</span>`;
        } else if (s.boundary_blocked) {
          rowCls = "row-block";
          evtBadge = `<span class="evt-tag evt-block">🧱触界</span>`;
        }
        const isLatest = idx === steps.length - 1;
        if (isLatest) rowCls += " row-active";

        const srcShort =
          s.position_source === "apriltag_verified"
            ? "Tag一致"
            : s.position_source === "apriltag_mismatch"
              ? "Tag冲突"
              : s.position_source === "operator_confirmed"
                ? "人工确认"
                : s.position_source === "uncertain"
                  ? "不确定"
                  : "推算";

        return `
          <tr class="${rowCls}">
            <td>${s.step_index}</td>
            <td>(${s.prev_pos[0]},${s.prev_pos[1]})→(${s.next_pos[0]},${s.next_pos[1]})</td>
            <td>${iA}</td>
            <td>${eA}</td>
            <td>${body}</td>
            <td>${evtBadge}</td>
            <td>${srcShort}</td>
          </tr>`;
      })
      .join("");

    tbody.innerHTML = html;
    const wrap = $("step-log-wrap");
    wrap.scrollTop = wrap.scrollHeight;
  }

  // -------------------- High-DPI Arena Canvas Rendering --------------------
  let canvasCssW = 600;
  let canvasCssH = 500;
  let resizePending = false;

  function requestCanvasResize() {
    resizePending = true;
  }

  function syncCanvasSize() {
    const wrap = $("canvas-wrap");
    const canvas = $("lake-canvas");
    if (!wrap || !canvas) return;
    const rect = wrap.getBoundingClientRect();
    const w = Math.max(220, Math.floor(rect.width - 16));
    const h = Math.max(220, Math.floor(rect.height - 16));
    const dpr = window.devicePixelRatio || 1;
    if (canvasCssW !== w || canvasCssH !== h || canvas.width !== Math.round(w * dpr)) {
      canvasCssW = w;
      canvasCssH = h;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    resizePending = false;
  }

  function toDisplayRow(r, rows) {
    return state.viewMode === "pilot" ? rows - 1 - r : r;
  }

  function actionToScreenVec(actionId) {
    const a = ACTION_META[actionId];
    if (!a) return { dx: 0, dy: 0 };
    const dx = a.dc;
    const dy = state.viewMode === "pilot" ? -a.dr : a.dr;
    return { dx, dy };
  }

  function getCanvasPalette() {
    if (state.theme === "light") {
      return {
        bgBoard: "#dbe8f5",
        cellF: "#f3f9ff",
        cellFBorder: "#9ec0de",
        cellS: "#ccfbf1",
        cellSBorder: "#0d9488",
        cellSText: "#0f766e",
        cellG: "#fef08a",
        cellGBorder: "#ca8a04",
        cellGText: "#854d0e",
        cellH: "#450a0a",
        cellHStripe: "#991b1b",
        cellHBorder: "#dc2626",
        cellHText: "#fecaca",
        axisText: "#334e68",
        policyArrow: "rgba(2, 132, 199, 0.55)",
        trajNormal: "#0284c7",
        trajSlip: "#d97706",
        trajBlock: "#0284c7",
        droneBody: "#0f172a",
        droneBackArm: "#475569",
        droneFrontArm: "#ffffff",
        tagText: "#0f172a",
        badgeBg: "rgba(255, 255, 255, 0.94)",
      };
    }
    return {
      bgBoard: "#071423",
      cellF: "#10253d",
      cellFBorder: "#23476d",
      cellS: "#0d3b3e",
      cellSBorder: "#14b8a6",
      cellSText: "#5eead4",
      cellG: "#423308",
      cellGBorder: "#facc15",
      cellGText: "#fde047",
      cellH: "#1c070a",
      cellHStripe: "#7f1d1d",
      cellHBorder: "#ef4444",
      cellHText: "#fca5a5",
      axisText: "#7ea1c4",
      policyArrow: "rgba(56, 189, 248, 0.55)",
      trajNormal: "#38bdf8",
      trajSlip: "#f59e0b",
      trajBlock: "#38bdf8",
      droneBody: "#0f172a",
      droneBackArm: "#64748b",
      droneFrontArm: "#f8fafc",
      tagText: "#f8fafc",
      badgeBg: "rgba(7, 17, 29, 0.92)",
    };
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function renderCanvas(d, nowMs = performance.now()) {
    if (state.tab === "editor") return;
    if (resizePending) syncCanvasSize();

    const canvas = $("lake-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, canvasCssW, canvasCssH);

    const emptyOverlay = $("canvas-empty-overlay");
    if (!d || !d.map || !d.map.grid || !d.map.grid.length) {
      emptyOverlay.classList.remove("hidden");
      ctx.restore();
      return;
    }
    emptyOverlay.classList.add("hidden");

    const pal = getCanvasPalette();
    const grid = d.map.grid;
    const rows = grid.length;
    const cols = grid[0].length;
    const weights = d.map.cell_weights;
    const tagMap = d.map.tag_map || {};

    // Reverse lookup tag ID by (r,c)
    const posToTag = {};
    Object.entries(tagMap).forEach(([tid, pos]) => {
      if (Array.isArray(pos) && pos.length >= 2) {
        posToTag[`${pos[0]},${pos[1]}`] = tid;
      }
    });

    // Layout geometry
    const padLeft = 36;
    const padTop = 30;
    const padRight = 24;
    const padBottom = 34;
    const availW = Math.max(120, canvasCssW - padLeft - padRight);
    const availH = Math.max(120, canvasCssH - padTop - padBottom);
    const cellSize = Math.floor(Math.min(availW / cols, availH / rows));
    const boardW = cellSize * cols;
    const boardH = cellSize * rows;
    const ox = Math.floor((canvasCssW - boardW) / 2) + 4;
    const oy = Math.floor((canvasCssH - boardH) / 2);
    const gap = Math.max(2, Math.floor(cellSize * 0.055));

    const cellCenter = (r, c) => ({
      x: ox + (c + 0.5) * cellSize,
      y: oy + (toDisplayRow(r, rows) + 0.5) * cellSize,
    });

    // Board outer frame
    drawRoundedRect(ctx, ox - 8, oy - 8, boardW + 16, boardH + 16, 14);
    ctx.fillStyle = pal.bgBoard;
    ctx.fill();
    ctx.strokeStyle = pal.cellFBorder;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Axis labels
    ctx.font = `700 ${Math.max(10, Math.min(13, Math.floor(cellSize * 0.16)))}px ${getComputedStyle(document.body).getPropertyValue("--font-mono")}`;
    ctx.fillStyle = pal.axisText;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let c = 0; c < cols; c++) {
      ctx.fillText(`c${c}`, ox + (c + 0.5) * cellSize, oy - 18);
    }
    ctx.textAlign = "right";
    for (let r = 0; r < rows; r++) {
      const dr = toDisplayRow(r, rows);
      ctx.fillText(`r${r}`, ox - 14, oy + (dr + 0.5) * cellSize);
    }

    // View orientation hint at bottom of board
    ctx.textAlign = "center";
    ctx.font = `600 11px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
    ctx.fillStyle = pal.axisText;
    const viewNote =
      state.viewMode === "pilot"
        ? "▲ 实机飞手视角：向上=前飞(r增大) · 向右=右移(c增大) · (0,0) 在左下"
        : "▼ Gym 标准视角：(0,0) 在左上 · r 向下增大 · c 向右增大";
    ctx.fillText(viewNote, ox + boardW / 2, oy + boardH + 20);

    // State values min/max for heatmap
    const sVals = Array.isArray(d.state_values) ? d.state_values : null;
    let vMin = 0;
    let vMax = 1;
    if (sVals && sVals.length) {
      vMin = Math.min(...sVals);
      vMax = Math.max(...sVals);
      if (Math.abs(vMax - vMin) < 1e-6) vMax = vMin + 1;
    }

    // 1. Draw Cells
    const pulse = 0.5 + 0.5 * Math.sin(nowMs / 360);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const ch = grid[r][c];
        const dr = toDisplayRow(r, rows);
        const x = ox + c * cellSize + gap / 2;
        const y = oy + dr * cellSize + gap / 2;
        const w = cellSize - gap;
        const h = cellSize - gap;
        const rad = Math.max(5, Math.floor(cellSize * 0.11));

        drawRoundedRect(ctx, x, y, w, h, rad);

        if (ch === "H") {
          // Hazard abyss with diagonal stripes
          ctx.fillStyle = pal.cellH;
          ctx.fill();
          ctx.save();
          ctx.clip();
          ctx.strokeStyle = pal.cellHStripe;
          ctx.lineWidth = Math.max(3, cellSize * 0.08);
          const step = Math.max(10, cellSize * 0.22);
          for (let dLine = -h; dLine < w + h; dLine += step) {
            ctx.beginPath();
            ctx.moveTo(x + dLine, y);
            ctx.lineTo(x + dLine - h, y + h);
            ctx.stroke();
          }
          ctx.restore();
          drawRoundedRect(ctx, x, y, w, h, rad);
          ctx.strokeStyle = pal.cellHBorder;
          ctx.lineWidth = 2;
          ctx.stroke();
        } else if (ch === "S") {
          ctx.fillStyle = pal.cellS;
          ctx.fill();
          ctx.strokeStyle = pal.cellSBorder;
          ctx.lineWidth = 2.2;
          ctx.stroke();
        } else if (ch === "G") {
          ctx.fillStyle = pal.cellG;
          ctx.fill();
          ctx.strokeStyle = pal.cellGBorder;
          ctx.lineWidth = 2.5 + pulse * 1.4;
          ctx.stroke();
        } else {
          ctx.fillStyle = pal.cellF;
          ctx.fill();

          // Optional V(s) value heatmap overlay
          if (state.showValues && sVals) {
            const st = r * cols + c;
            const norm = Math.max(0, Math.min(1, (sVals[st] - vMin) / (vMax - vMin)));
            ctx.fillStyle = `rgba(16, 185, 129, ${(0.08 + norm * 0.45).toFixed(3)})`;
            ctx.fill();
          }

          ctx.strokeStyle = pal.cellFBorder;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        // Cell semantic badges / icons
        if (ch === "S") {
          ctx.fillStyle = pal.cellSText;
          ctx.font = `900 ${Math.max(11, Math.floor(cellSize * 0.21))}px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText("S 起点", x + 6, y + 5);
        } else if (ch === "G") {
          ctx.fillStyle = pal.cellGText;
          ctx.font = `900 ${Math.max(14, Math.floor(cellSize * 0.30))}px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("★", x + w / 2, y + h * 0.42);
          ctx.font = `800 ${Math.max(10, Math.floor(cellSize * 0.16))}px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
          ctx.fillText("G 目标", x + w / 2, y + h * 0.74);
        } else if (ch === "H") {
          ctx.fillStyle = pal.cellHText;
          ctx.font = `900 ${Math.max(12, Math.floor(cellSize * 0.24))}px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("H", x + w / 2, y + h * 0.45);
          if (cellSize >= 56) {
            ctx.font = `700 ${Math.max(9, Math.floor(cellSize * 0.14))}px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
            ctx.fillText("冰洞", x + w / 2, y + h * 0.74);
          }
        }

        // Optional Cell Weights badge
        if (weights && weights[r] && typeof weights[r][c] === "number" && ch !== "H") {
          const wVal = weights[r][c];
          if (Math.abs(wVal - 1.0) > 1e-4 || cellSize >= 58) {
            const label = `w=${wVal.toFixed(1)}`;
            ctx.font = `700 ${Math.max(9, Math.floor(cellSize * 0.135))}px ${getComputedStyle(document.body).getPropertyValue("--font-mono")}`;
            const tw = ctx.measureText(label).width + 6;
            const th = Math.max(13, Math.floor(cellSize * 0.17));
            drawRoundedRect(ctx, x + w - tw - 4, y + 4, tw, th, 4);
            ctx.fillStyle = wVal > 1.2 ? "rgba(245, 158, 11, 0.28)" : "rgba(56, 189, 248, 0.18)";
            ctx.fill();
            ctx.fillStyle = wVal > 1.2 ? "#fbbf24" : pal.axisText;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(label, x + w - tw / 2 - 4, y + 4 + th / 2);
          }
        }

        // Optional AprilTag badge in bottom-left
        const tid = posToTag[`${r},${c}`];
        if (tid !== undefined && cellSize >= 52) {
          ctx.font = `700 ${Math.max(9, Math.floor(cellSize * 0.12))}px ${getComputedStyle(document.body).getPropertyValue("--font-mono")}`;
          ctx.fillStyle = pal.axisText;
          ctx.textAlign = "left";
          ctx.textBaseline = "bottom";
          ctx.fillText(`T${tid}`, x + 5, y + h - 4);
        }

        // Optional V(s) value text in bottom-right (skip terminal H/G & crowded S/drone cell)
        const isDroneHere = d.current_pos && d.current_pos[0] === r && d.current_pos[1] === c;
        if (state.showValues && sVals && ch === "F" && !isDroneHere && cellSize >= 52) {
          const st = r * cols + c;
          ctx.font = `700 ${Math.max(9, Math.min(12, Math.floor(cellSize * 0.14)))}px ${getComputedStyle(document.body).getPropertyValue("--font-mono")}`;
          ctx.fillStyle = pal.tagText;
          ctx.textAlign = "right";
          ctx.textBaseline = "bottom";
          ctx.fillText(sVals[st].toFixed(2), x + w - 4, y + h - 3);
        }

        // 2. Greedy Policy Overlay Arrow on safe cells
        if (state.showPolicy && Array.isArray(d.greedy_policy) && (ch === "F" || ch === "S")) {
          const st = r * cols + c;
          const act = d.greedy_policy[st];
          if (act !== undefined && act !== null) {
            const vec = actionToScreenVec(act);
            drawPolicyArrow(ctx, x + w / 2, y + h / 2, vec.dx, vec.dy, cellSize * 0.24, pal.policyArrow);
          }
        }
      }
    }

    // 3. Draw Pending Pause Target Markers (if paused with expected / apriltag pos)
    if (d.outcome === "paused") {
      if (d.pending_expected_pos) {
        drawTargetMarker(ctx, cellCenter(d.pending_expected_pos[0], d.pending_expected_pos[1]), cellSize * 0.42, "#38bdf8", "预期格", pulse);
      }
      if (d.pending_apriltag_pos) {
        drawTargetMarker(ctx, cellCenter(d.pending_apriltag_pos[0], d.pending_apriltag_pos[1]), cellSize * 0.36, "#f59e0b", "Tag格", pulse);
      }
    }

    // 4. Draw Complete Flight Trajectory (from steps for rich slip/block visuals)
    const steps = d.steps || [];
    if (steps.length > 0) {
      drawStepTrajectory(ctx, steps, cellCenter, cellSize, pal, pulse);
    }

    // 5. Draw Drone Icon at Smoothly Interpolated Position
    let droneR = d.current_pos ? d.current_pos[0] : 0;
    let droneC = d.current_pos ? d.current_pos[1] : 0;
    if (!d.isReplay && !d.isPreview) {
      droneR = state.anim.curR;
      droneC = state.anim.curC;
    }
    const dPos = cellCenter(droneR, droneC);
    const noseVec = computeDroneNoseScreenVec(d.arena?.heading_preset || $("sel-heading").value);
    drawDroneIcon(ctx, dPos.x, dPos.y, cellSize, d, noseVec, pal, nowMs);

    ctx.restore();
  }

  function drawPolicyArrow(ctx, cx, cy, dx, dy, len, color) {
    const x1 = cx - dx * len * 0.55;
    const y1 = cy - dy * len * 0.55;
    const x2 = cx + dx * len * 0.72;
    const y2 = cy + dy * len * 0.72;
    const head = Math.max(5, len * 0.42);
    const angle = Math.atan2(y2 - y1, x2 - x1);

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = Math.max(2, len * 0.14);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawTargetMarker(ctx, pt, radius, color, label, pulse) {
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius * (0.94 + 0.08 * pulse), 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    ctx.font = "800 11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(label, pt.x, pt.y - radius - 3);
    ctx.restore();
  }

  function drawStepTrajectory(ctx, steps, cellCenter, cellSize, pal, pulse) {
    const lineW = Math.max(2.6, cellSize * 0.055);
    const total = steps.length;

    steps.forEach((s, idx) => {
      const p1 = cellCenter(s.prev_pos[0], s.prev_pos[1]);
      const p2 = cellCenter(s.next_pos[0], s.next_pos[1]);
      const ageRatio = total > 1 ? 0.48 + 0.52 * (idx / (total - 1)) : 1;

      if (s.boundary_blocked || (s.prev_pos[0] === s.next_pos[0] && s.prev_pos[1] === s.next_pos[1])) {
        // Boundary blocked pulse bounce ring
        const vec = actionToScreenVec(s.executed_action);
        const rBounce = cellSize * (0.30 + 0.05 * pulse);
        ctx.save();
        ctx.strokeStyle = s.slipped ? pal.trajSlip : pal.trajBlock;
        if (s.slipped) ctx.setLineDash([6, 4]);
        ctx.globalAlpha = 0.9;
        ctx.lineWidth = Math.max(2.2, lineW * 0.85);
        ctx.beginPath();
        ctx.arc(p1.x, p1.y, rBounce, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Wall impact tick
        const wx = p1.x + vec.dx * cellSize * 0.43;
        const wy = p1.y + vec.dy * cellSize * 0.43;
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(wx - vec.dy * cellSize * 0.14, wy - vec.dx * cellSize * 0.14);
        ctx.lineTo(wx + vec.dy * cellSize * 0.14, wy + vec.dx * cellSize * 0.14);
        ctx.stroke();
        if (s.slipped) {
          ctx.fillStyle = "#fef08a";
          ctx.font = `900 ${Math.max(12, Math.floor(cellSize * 0.18))}px sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("⚡", wx, wy);
        }
        ctx.restore();
        return;
      }

      // Slight lateral offset for back-and-forth revisiting clarity
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy) || 1;
      const nx = -dy / dist;
      const ny = dx / dist;
      const jitter = ((idx % 3) - 1) * Math.min(4, cellSize * 0.045);

      const x1 = p1.x + nx * jitter;
      const y1 = p1.y + ny * jitter;
      const x2 = p2.x + nx * jitter;
      const y2 = p2.y + ny * jitter;

      ctx.save();
      ctx.globalAlpha = ageRatio;
      ctx.lineWidth = s.slipped ? lineW * 1.15 : lineW;
      ctx.lineCap = "round";

      if (s.slipped) {
        ctx.strokeStyle = pal.trajSlip;
        ctx.setLineDash([8, 5]);
      } else {
        const grad = ctx.createLinearGradient(x1, y1, x2, y2);
        grad.addColorStop(0, "#0ea5e9");
        grad.addColorStop(1, "#22d3ee");
        ctx.strokeStyle = grad;
      }

      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Midpoint directional arrow
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      const ang = Math.atan2(y2 - y1, x2 - x1);
      const aLen = Math.max(6, cellSize * 0.11);
      ctx.fillStyle = s.slipped ? pal.trajSlip : pal.trajNormal;
      ctx.beginPath();
      ctx.moveTo(mx + aLen * 0.6 * Math.cos(ang), my + aLen * 0.6 * Math.sin(ang));
      ctx.lineTo(mx - aLen * Math.cos(ang - 0.55), my - aLen * Math.sin(ang - 0.55));
      ctx.lineTo(mx - aLen * Math.cos(ang + 0.55), my - aLen * Math.sin(ang + 0.55));
      ctx.closePath();
      ctx.fill();

      // Step dot + number badge (for non-crowded cells)
      const dotR = Math.max(6, Math.min(9.5, cellSize * 0.11));
      ctx.beginPath();
      ctx.arc(x1, y1, dotR, 0, Math.PI * 2);
      ctx.fillStyle = s.slipped ? pal.trajSlip : "#0369a1";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = `800 ${Math.max(8, Math.floor(dotR * 1.15))}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(s.step_index), x1, y1 + 0.5);

      // Slip lightning star badge near midpoint
      if (s.slipped) {
        ctx.fillStyle = "#fef08a";
        ctx.font = `900 ${Math.max(12, Math.floor(cellSize * 0.18))}px sans-serif`;
        ctx.fillText("⚡", mx + nx * 12, my + ny * 12);
      }

      ctx.restore();
    });
  }

  function computeDroneNoseScreenVec(headingPreset) {
    // Map which MapAction corresponds to BodyDirection.FORWARD
    const forwardActionByPreset = {
      course_pdf_pilot_view: 1, // DOWN
      facing_up: 3,             // UP
      facing_down: 1,           // DOWN
      facing_right: 2,          // RIGHT
      facing_left: 0,           // LEFT
    };
    const act = forwardActionByPreset[headingPreset] ?? 1;
    return actionToScreenVec(act);
  }

  function drawDroneIcon(ctx, cx, cy, cellSize, d, noseVec, pal, nowMs) {
    const r = Math.max(14, Math.min(34, cellSize * 0.29));
    const headingAngle = Math.atan2(noseVec.dy, noseVec.dx) + Math.PI / 2; // 0 = screen up
    const pulse = 0.5 + 0.5 * Math.sin(nowMs / 240);

    // Status halo color
    let statusColor = "#38bdf8";
    if (d.outcome === "paused" || d.position_uncertain) statusColor = "#ef4444";
    else if (d.outcome === "goal") statusColor = "#10b981";
    else if (d.outcome === "hole") statusColor = "#ef4444";
    else if (d.last_step?.slipped) statusColor = "#f59e0b";

    // Outer glow ring
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r * (1.28 + 0.12 * pulse), 0, Math.PI * 2);
    ctx.fillStyle = statusColor;
    ctx.globalAlpha = 0.18;
    ctx.fill();
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 2;
    ctx.strokeStyle = statusColor;
    ctx.stroke();
    ctx.restore();

    // Rotated quadcopter body (front = -Y in local space)
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(headingAngle);

    const armLen = r * 0.85;
    const rotorR = r * 0.36;

    // Back arms (dark grey)
    ctx.strokeStyle = pal.droneBackArm;
    ctx.lineWidth = Math.max(3, r * 0.16);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-armLen * 0.72, armLen * 0.72);
    ctx.moveTo(0, 0);
    ctx.lineTo(armLen * 0.72, armLen * 0.72);
    ctx.stroke();

    // Front WHITE arms (FH0C nose = white arms)
    ctx.strokeStyle = pal.droneFrontArm;
    ctx.lineWidth = Math.max(3.5, r * 0.19);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-armLen * 0.72, -armLen * 0.72);
    ctx.moveTo(0, 0);
    ctx.lineTo(armLen * 0.72, -armLen * 0.72);
    ctx.stroke();

    // 4 Rotors
    const rotorPts = [
      [-armLen * 0.72, -armLen * 0.72, true],
      [armLen * 0.72, -armLen * 0.72, true],
      [-armLen * 0.72, armLen * 0.72, false],
      [armLen * 0.72, armLen * 0.72, false],
    ];
    rotorPts.forEach(([rx, ry, isFront], i) => {
      ctx.beginPath();
      ctx.arc(rx, ry, rotorR, 0, Math.PI * 2);
      ctx.fillStyle = isFront ? "rgba(255,255,255,0.22)" : "rgba(148,163,184,0.18)";
      ctx.fill();
      ctx.strokeStyle = isFront ? "#f8fafc" : "#94a3b8";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Spinning blade line when in air
      if (d.in_air) {
        const spin = state.anim.rotorAngle * (i % 2 === 0 ? 1 : -1);
        ctx.beginPath();
        ctx.moveTo(rx - Math.cos(spin) * rotorR * 0.8, ry - Math.sin(spin) * rotorR * 0.8);
        ctx.lineTo(rx + Math.cos(spin) * rotorR * 0.8, ry + Math.sin(spin) * rotorR * 0.8);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    });

    // Central fuselage
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.36, 0, Math.PI * 2);
    ctx.fillStyle = pal.droneBody;
    ctx.fill();
    ctx.strokeStyle = statusColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Nose direction triangle (points forward)
    ctx.beginPath();
    ctx.moveTo(0, -r * 0.92);
    ctx.lineTo(-r * 0.24, -r * 0.45);
    ctx.lineTo(r * 0.24, -r * 0.45);
    ctx.closePath();
    ctx.fillStyle = "#38bdf8";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Status LED in center
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.14, 0, Math.PI * 2);
    ctx.fillStyle = statusColor;
    ctx.fill();

    ctx.restore();

    // Floating Coordinate + Position Source HUD Pill below drone
    const cur = d.current_pos || [0, 0];
    const shortSrc = POSITION_SOURCE_SHORT[d.position_source] || d.position_source_label || "";
    const tagLine = `(${cur[0]},${cur[1]}) ${shortSrc}`;
    ctx.save();
    const fontPx = state.demoHud ? 12.5 : Math.max(10, Math.min(11.5, cellSize * 0.13));
    ctx.font = `700 ${fontPx}px ${getComputedStyle(document.body).getPropertyValue("--font-sans")}`;
    const tw = ctx.measureText(tagLine).width + 12;
    const th = fontPx + 7;
    let bx = cx - tw / 2;
    let by = cy + r + 5;
    // Clamp inside canvas so label is never clipped!
    bx = Math.max(6, Math.min(canvasCssW - tw - 6, bx));
    if (by + th > canvasCssH - 6) by = cy - r - th - 5;

    drawRoundedRect(ctx, bx, by, tw, th, 6);
    ctx.fillStyle = pal.badgeBg;
    ctx.fill();
    ctx.strokeStyle = statusColor;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.fillStyle = pal.tagText;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(tagLine, bx + tw / 2, by + th / 2 + 0.5);
    ctx.restore();
  }

  // -------------------- Smooth Animation Loop --------------------
  function startAnimationLoop() {
    const tick = (now) => {
      const dt = Math.min(0.05, (now - (state.anim.lastTs || now)) / 1000);
      state.anim.lastTs = now;

      const lerpFactor = 1 - Math.exp(-13 * dt);
      state.anim.curR += (state.anim.targetR - state.anim.curR) * lerpFactor;
      state.anim.curC += (state.anim.targetC - state.anim.curC) * lerpFactor;
      if (Math.abs(state.anim.targetR - state.anim.curR) < 0.002) state.anim.curR = state.anim.targetR;
      if (Math.abs(state.anim.targetC - state.anim.curC) < 0.002) state.anim.curC = state.anim.targetC;

      state.anim.rotorAngle = (state.anim.rotorAngle + dt * 18) % (Math.PI * 2);

      if (state.tab !== "editor") {
        renderCanvas(getDisplayContext(), now);
      }
      window.requestAnimationFrame(tick);
    };
    window.requestAnimationFrame(tick);
  }

  // -------------------- Mission API Actions --------------------
  async function loadMissionAction() {
    const mapName = $("sel-map").value;
    const mode = $("sel-mode").value;
    const bp = $("sel-boundary").value;
    const modelId = $("sel-model").value || "auto";
    const seedStr = $("inp-seed").value.trim();
    const seed = seedStr === "" ? null : parseInt(seedStr, 10);
    const interval = parseFloat($("rng-interval").value) || 0.6;
    const headingPreset = $("sel-heading").value || "course_pdf_pilot_view";
    const apriltagEnabled = $("chk-apriltag").checked;
    const strictCompat = $("chk-strict").checked;

    try {
      const data = await apiRequest("/api/mission/load", {
        method: "POST",
        body: JSON.stringify({
          map_name: mapName,
          model_id: modelId,
          mode,
          boundary_policy: bp,
          seed: Number.isFinite(seed) ? seed : null,
          step_interval_sec: interval,
          heading_preset: headingPreset,
          apriltag_enabled: apriltagEnabled,
          strict_compatibility: strictCompat,
        }),
      });
      applyServerState(data, false);
      showToast(`已加载任务：${mapName} (${mode})`, "ok");
    } catch (err) {
      showToast(`加载任务失败：${err.message}`, "err", 5000);
    }
  }

  async function startMissionAction() {
    const interval = parseFloat($("rng-interval").value) || 0.6;
    try {
      const data = await apiRequest("/api/mission/start", {
        method: "POST",
        body: JSON.stringify({ step_interval_sec: interval }),
      });
      applyServerState(data, false);
    } catch (err) {
      showToast(`开始失败：${err.message}`, "err");
    }
  }

  async function pauseMissionAction() {
    try {
      const data = await apiRequest("/api/mission/pause", { method: "POST", body: "{}" });
      applyServerState(data, false);
    } catch (err) {
      showToast(`暂停失败：${err.message}`, "err");
    }
  }

  async function stepMissionAction() {
    try {
      const data = await apiRequest("/api/mission/step", { method: "POST", body: "{}" });
      applyServerState(data, false);
    } catch (err) {
      showToast(`单步执行失败：${err.message}`, "err");
    }
  }

  async function resetMissionAction(overrideSeed = undefined) {
    const seedStr = $("inp-seed").value.trim();
    const seed =
      overrideSeed !== undefined
        ? overrideSeed
        : seedStr === ""
          ? null
          : parseInt(seedStr, 10);
    try {
      const data = await apiRequest("/api/mission/reset", {
        method: "POST",
        body: JSON.stringify({ seed: Number.isFinite(seed) ? seed : null }),
      });
      applyServerState(data, false);
      showToast(`已重置任务${seed !== null ? ` (seed=${seed})` : ""}`, "info");
    } catch (err) {
      showToast(`重置失败：${err.message}`, "err");
    }
  }

  async function abortMissionAction(reason = "操作员点击紧急降落/中止") {
    try {
      const data = await apiRequest("/api/mission/abort", {
        method: "POST",
        body: JSON.stringify({ reason }),
      });
      applyServerState(data, false);
      showToast("已执行安全降落并中止任务", "warn");
    } catch (err) {
      showToast(`中止失败：${err.message}`, "err");
    }
  }

  async function confirmPositionAction(row, col, note = "") {
    try {
      const data = await apiRequest("/api/mission/confirm_position", {
        method: "POST",
        body: JSON.stringify({ row: parseInt(row, 10), col: parseInt(col, 10), note }),
      });
      applyServerState(data, false);
      showToast(`已人工确认位置 (${row}, ${col}) 并恢复任务`, "ok");
    } catch (err) {
      showToast(`位置确认失败：${err.message}`, "err");
    }
  }

  async function injectFaultAction(faultType) {
    const customTagStr = $("inp-fault-tag").value.trim();
    const customTag = customTagStr === "" ? null : parseInt(customTagStr, 10);
    try {
      const data = await apiRequest("/api/mission/inject_fault", {
        method: "POST",
        body: JSON.stringify({
          fault_type: faultType,
          custom_tag_id: Number.isFinite(customTag) ? customTag : null,
        }),
      });
      applyServerState(data, false);
      if (faultType === "clear") {
        showToast("已清除预约异常", "info");
      } else {
        showToast(`已预约下一步异常：${FAULT_LABELS[faultType] || faultType}`, "warn");
      }
    } catch (err) {
      showToast(`异常注入失败：${err.message}`, "err");
    }
  }

  async function saveEpisodeAction() {
    try {
      const res = await apiRequest("/api/mission/save_episode", { method: "POST", body: "{}" });
      if (res.state) applyServerState(res.state, false);
      showToast(`轨迹已导出：${res.filename || res.saved_path}`, "ok", 4200);
      refreshCatalogOnly();
    } catch (err) {
      showToast(`导出轨迹失败：${err.message}`, "err");
    }
  }

  // -------------------- History Replay --------------------
  function renderReplayEpisodeList() {
    const list = $("replay-episode-list");
    const eps = state.catalog.saved_episodes || [];
    if (!eps.length) {
      list.innerHTML = `<div class="empty-hint">暂无已保存轨迹，请先在主控台运行并导出。</div>`;
      return;
    }
    list.innerHTML = eps
      .map((ep) => {
        const active = ep.filename === state.replay.filename ? "active" : "";
        const outMeta = OUTCOME_META[ep.outcome] || OUTCOME_META.idle;
        return `
          <button class="ep-item ${active}" data-filename="${escapeHtml(ep.filename)}">
            <div class="ep-top">
              <span class="ep-name" title="${escapeHtml(ep.filename)}">${escapeHtml(ep.map_name || ep.filename)}</span>
              <span class="outcome-pill ${outMeta.cls}" style="padding:1px 6px;font-size:10px;">${ep.outcome}</span>
            </div>
            <div class="ep-meta">${ep.mode || "?"} · ${ep.total_steps ?? 0}步 · 偏移${ep.slip_count ?? 0}</div>
            <div class="ep-meta" style="opacity:0.7;">${escapeHtml(ep.filename)}</div>
          </button>`;
      })
      .join("");

    list.querySelectorAll(".ep-item").forEach((btn) => {
      btn.addEventListener("click", () => loadEpisodeForReplay(btn.dataset.filename));
    });
  }

  async function loadEpisodeForReplay(filename) {
    stopReplayPlayback();
    try {
      const rec = await apiRequest(`/api/episodes/${encodeURIComponent(filename)}`);
      state.replay.filename = filename;
      state.replay.record = rec;
      const total = (rec.steps || []).length;
      state.replay.frame = total;

      $("replay-title").textContent = `${rec.map_name} · ${rec.mode} · ${rec.outcome}`;
      $("rng-replay").max = String(total);
      $("rng-replay").value = String(total);
      $("replay-frame-label").textContent = `${total} / ${total}`;
      renderReplayEpisodeList();
      renderAll();
    } catch (err) {
      showToast(`加载历史轨迹失败：${err.message}`, "err");
    }
  }

  function setReplayFrame(frame) {
    if (!state.replay.record) return;
    const total = (state.replay.record.steps || []).length;
    state.replay.frame = Math.max(0, Math.min(total, frame));
    $("rng-replay").value = String(state.replay.frame);
    $("replay-frame-label").textContent = `${state.replay.frame} / ${total}`;
    renderAll();
  }

  function stopReplayPlayback() {
    state.replay.playing = false;
    if (state.replay.timer) {
      window.clearInterval(state.replay.timer);
      state.replay.timer = null;
    }
    $("btn-rep-play").textContent = "▶ 播放";
  }

  function toggleReplayPlayback() {
    if (!state.replay.record) {
      showToast("请先从左侧选择一条历史轨迹", "warn");
      return;
    }
    if (state.replay.playing) {
      stopReplayPlayback();
      return;
    }
    const total = (state.replay.record.steps || []).length;
    if (state.replay.frame >= total) {
      setReplayFrame(0);
    }
    state.replay.playing = true;
    $("btn-rep-play").textContent = "⏸ 暂停";
    state.replay.timer = window.setInterval(() => {
      const next = state.replay.frame + 1;
      if (next > total) {
        stopReplayPlayback();
        return;
      }
      setReplayFrame(next);
    }, state.replay.speedMs);
  }

  // -------------------- Map Editor --------------------
  function resizeEditorGrid(newRows, newCols) {
    const rCount = Math.max(2, Math.min(12, parseInt(newRows, 10) || 4));
    const cCount = Math.max(2, Math.min(12, parseInt(newCols, 10) || 4));
    const nextGrid = [];
    const nextWeights = [];
    for (let r = 0; r < rCount; r++) {
      const gRow = [];
      const wRow = [];
      for (let c = 0; c < cCount; c++) {
        gRow.push(state.editor.grid[r]?.[c] || "F");
        wRow.push(state.editor.weights[r]?.[c] ?? 1.0);
      }
      nextGrid.push(gRow);
      nextWeights.push(wRow);
    }
    // Ensure at least one S and G exist
    if (!nextGrid.some((row) => row.includes("S"))) nextGrid[0][0] = "S";
    if (!nextGrid.some((row) => row.includes("G"))) nextGrid[rCount - 1][cCount - 1] = "G";
    state.editor.rows = rCount;
    state.editor.cols = cCount;
    state.editor.grid = nextGrid;
    state.editor.weights = nextWeights;
    $("ed-rows").value = String(rCount);
    $("ed-cols").value = String(cCount);
    renderEditorGrid();
  }

  function loadEditorTemplate(size) {
    if (size === 4) {
      state.editor.rows = 4;
      state.editor.cols = 4;
      state.editor.grid = [
        ["S", "F", "F", "F"],
        ["F", "H", "F", "H"],
        ["F", "F", "F", "H"],
        ["H", "F", "F", "G"],
      ];
    } else {
      const raw = [
        "SFFFFFFF",
        "FFFFFFFF",
        "FFFHFFFF",
        "FFFFFHFF",
        "FFFHFFFF",
        "FHHFFFHF",
        "FHFFHFHF",
        "FFFHFFFG",
      ];
      state.editor.rows = 8;
      state.editor.cols = 8;
      state.editor.grid = raw.map((row) => row.split(""));
    }
    state.editor.weights = Array.from({ length: state.editor.rows }, () =>
      Array(state.editor.cols).fill(1.0)
    );
    $("ed-rows").value = String(state.editor.rows);
    $("ed-cols").value = String(state.editor.cols);
    renderEditorGrid();
  }

  function copyCurrentMapToEditor() {
    const d = getDisplayContext();
    const srcMap = d?.map || getSelectedMapObj();
    if (!srcMap || !srcMap.grid) return;
    state.editor.rows = srcMap.grid.length;
    state.editor.cols = srcMap.grid[0].length;
    state.editor.grid = srcMap.grid.map((row) => row.split(""));
    if (srcMap.cell_weights) {
      state.editor.useWeights = true;
      $("chk-ed-weights").checked = true;
      $("ed-weight-input-row").classList.remove("hidden");
      state.editor.weights = srcMap.cell_weights.map((row) => row.slice());
    } else {
      state.editor.weights = Array.from({ length: state.editor.rows }, () =>
        Array(state.editor.cols).fill(1.0)
      );
    }
    $("ed-rows").value = String(state.editor.rows);
    $("ed-cols").value = String(state.editor.cols);
    $("ed-name").value = `${srcMap.name}_custom`;
    $("ed-display").value = `${srcMap.display_name || srcMap.name} (自定义)`;
    renderEditorGrid();
    showToast("已复制当前地图到编辑器", "info");
  }

  function validateEditorMap() {
    const { rows, cols, grid } = state.editor;
    const starts = [];
    const goals = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (grid[r][c] === "S") starts.push([r, c]);
        if (grid[r][c] === "G") goals.push([r, c]);
      }
    }
    if (starts.length !== 1) return { ok: false, msg: `✗ 必须恰好有 1 个起点 S（当前 ${starts.length} 个）` };
    if (goals.length < 1) return { ok: false, msg: "✗ 至少需要 1 个目标 G" };

    // BFS shortest safe path
    const start = starts[0];
    const visited = new Set([`${start[0]},${start[1]}`]);
    const queue = [[start[0], start[1], 0]];
    while (queue.length) {
      const [r, c, dist] = queue.shift();
      if (grid[r][c] === "G") {
        return { ok: true, msg: `✓ 连通性正常 · 最短安全路径：${dist} 步`, dist };
      }
      for (const a of ACTION_META) {
        const nr = r + a.dr;
        const nc = c + a.dc;
        const key = `${nr},${nc}`;
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !visited.has(key) && grid[nr][nc] !== "H") {
          visited.add(key);
          queue.push([nr, nc, dist + 1]);
        }
      }
    }
    return { ok: false, msg: "✗ S 到 G 无安全通路（被冰洞完全阻断）" };
  }

  function renderEditorGrid() {
    const { rows, cols, grid, weights, useWeights } = state.editor;
    const container = $("ed-grid");
    const cellPx = Math.max(42, Math.min(82, Math.floor(540 / Math.max(rows, cols))));
    container.style.gridTemplateColumns = `repeat(${cols}, ${cellPx}px)`;
    container.style.setProperty("--ed-cell-size", `${cellPx}px`);
    container.innerHTML = "";

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const ch = grid[r][c];
        const cell = document.createElement("div");
        cell.className = `ed-cell ed-cell-${ch}`;
        const wHtml = useWeights
          ? `<span class="ed-cell-weight">w=${(weights[r][c] ?? 1).toFixed(1)}</span>`
          : "";
        cell.innerHTML = `<span class="ed-cell-coord">${r},${c}</span><span>${ch}</span>${wHtml}`;

        cell.addEventListener("click", (evt) => {
          if (useWeights && evt.shiftKey) {
            const val = parseFloat($("inp-ed-weight").value) || 1.0;
            state.editor.weights[r][c] = val;
            renderEditorGrid();
            return;
          }
          const brush = state.editor.brush;
          if (brush === "cycle") {
            const order = ["F", "H", "S", "G"];
            const next = order[(order.indexOf(ch) + 1) % order.length];
            if (next === "S") clearExistingStart();
            state.editor.grid[r][c] = next;
          } else {
            if (brush === "S") clearExistingStart();
            state.editor.grid[r][c] = brush;
          }
          renderEditorGrid();
        });

        cell.addEventListener("contextmenu", (evt) => {
          evt.preventDefault();
          if (!useWeights) return;
          const val = parseFloat($("inp-ed-weight").value) || 1.0;
          state.editor.weights[r][c] = Math.abs(state.editor.weights[r][c] - val) < 1e-4 ? 1.0 : val;
          renderEditorGrid();
        });

        container.appendChild(cell);
      }
    }

    const val = validateEditorMap();
    const valEl = $("ed-validation");
    valEl.className = `ed-validation ${val.ok ? "val-ok" : "val-err"}`;
    valEl.textContent = val.msg;
    $("btn-ed-save").disabled = !val.ok;
  }

  function clearExistingStart() {
    for (let r = 0; r < state.editor.rows; r++) {
      for (let c = 0; c < state.editor.cols; c++) {
        if (state.editor.grid[r][c] === "S") state.editor.grid[r][c] = "F";
      }
    }
  }

  async function saveEditorMapAction() {
    const val = validateEditorMap();
    if (!val.ok) {
      showToast(val.msg, "err");
      return;
    }
    const name = $("ed-name").value.trim().replace(/[^a-zA-Z0-9_\-]/g, "_");
    if (!name) {
      showToast("请输入合法的地图标识名", "warn");
      return;
    }
    const displayName = $("ed-display").value.trim() || name;
    const gridStrings = state.editor.grid.map((row) => row.join(""));
    const body = {
      name,
      display_name: displayName,
      grid: gridStrings,
      cell_weights: state.editor.useWeights ? state.editor.weights : null,
      tag_map: {},
    };
    try {
      const res = await apiRequest("/api/maps/save", {
        method: "POST",
        body: JSON.stringify(body),
      });
      showToast(
        `地图「${displayName}」保存成功！最短安全路径 ${res.shortest_safe_path_length} 步`,
        "ok",
        4500
      );
      await refreshCatalogOnly();
      $("sel-map").value = res.map?.name || name;
      updateModelSelectOptions();
    } catch (err) {
      showToast(`保存地图失败：${err.message}`, "err", 5000);
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // -------------------- Event Listeners Binding --------------------
  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    });

    // Theme & Demo HUD
    $("btn-theme").addEventListener("click", () => {
      setTheme(state.theme === "dark" ? "light" : "dark");
    });
    $("btn-demo-hud").addEventListener("click", () => {
      setDemoHud(!state.demoHud);
    });

    // Keyboard shortcut H for Demo HUD when not editing input
    window.addEventListener("keydown", (evt) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (evt.key === "h" || evt.key === "H") {
        setDemoHud(!state.demoHud);
      }
    });

    // Config selectors
    $("sel-map").addEventListener("change", () => {
      updateModelSelectOptions();
      renderAll();
    });
    $("sel-mode").addEventListener("change", () => {
      updateModelSelectOptions();
      renderAll();
    });
    $("sel-boundary").addEventListener("change", () => {
      updateModelSelectOptions();
    });
    $("sel-model").addEventListener("change", updateModelSummary);

    $("rng-interval").addEventListener("input", () => {
      $("interval-val").textContent = `${parseFloat($("rng-interval").value).toFixed(2)} s`;
    });

    const randomizeSeed = () => {
      const nextSeed = Math.floor(Math.random() * 99999) + 1;
      $("inp-seed").value = String(nextSeed);
      return nextSeed;
    };

    $("btn-rand-seed").addEventListener("click", () => {
      const s = randomizeSeed();
      showToast(`已生成随机种子 seed=${s}`, "info", 1800);
    });

    // Mission Buttons
    $("btn-load").addEventListener("click", loadMissionAction);
    $("btn-start").addEventListener("click", startMissionAction);
    $("btn-pause").addEventListener("click", pauseMissionAction);
    $("btn-step").addEventListener("click", stepMissionAction);
    $("btn-reset").addEventListener("click", () => resetMissionAction());
    $("btn-abort").addEventListener("click", () => abortMissionAction());
    $("btn-save-ep").addEventListener("click", saveEpisodeAction);

    // Demo HUD Quick Bar Buttons
    $("hud-btn-start").addEventListener("click", startMissionAction);
    $("hud-btn-pause").addEventListener("click", pauseMissionAction);
    $("hud-btn-step").addEventListener("click", stepMissionAction);
    $("hud-btn-reset").addEventListener("click", () => resetMissionAction());
    $("hud-btn-seed").addEventListener("click", () => {
      const s = randomizeSeed();
      resetMissionAction(s);
    });
    $("hud-btn-abort").addEventListener("click", () => abortMissionAction());

    // Pause confirmation
    $("btn-confirm-pos").addEventListener("click", () => {
      confirmPositionAction(
        $("inp-confirm-r").value,
        $("inp-confirm-c").value,
        $("inp-confirm-note").value.trim()
      );
    });
    $("btn-pause-abort").addEventListener("click", () => {
      abortMissionAction("位置不确定暂停后选择安全降落中止");
    });

    // Fault Injection buttons
    document.querySelectorAll("[data-fault]").forEach((btn) => {
      btn.addEventListener("click", () => injectFaultAction(btn.dataset.fault));
    });

    // Canvas overlay toggles
    $("chk-show-policy").addEventListener("change", (e) => {
      state.showPolicy = e.target.checked;
    });
    $("chk-show-values").addEventListener("change", (e) => {
      state.showValues = e.target.checked;
    });
    $("btn-view-mode").addEventListener("click", () => {
      state.viewMode = state.viewMode === "gym" ? "pilot" : "gym";
      $("view-mode-text").textContent =
        state.viewMode === "pilot" ? "🚁 飞手视角 (0,0左下)" : "📐 Gym视图 (0,0左上)";
    });

    // Replay controls
    $("btn-refresh-episodes").addEventListener("click", refreshCatalogOnly);
    $("btn-rep-first").addEventListener("click", () => {
      stopReplayPlayback();
      setReplayFrame(0);
    });
    $("btn-rep-prev").addEventListener("click", () => {
      stopReplayPlayback();
      setReplayFrame(state.replay.frame - 1);
    });
    $("btn-rep-play").addEventListener("click", toggleReplayPlayback);
    $("btn-rep-next").addEventListener("click", () => {
      stopReplayPlayback();
      setReplayFrame(state.replay.frame + 1);
    });
    $("btn-rep-last").addEventListener("click", () => {
      stopReplayPlayback();
      const total = (state.replay.record?.steps || []).length;
      setReplayFrame(total);
    });
    $("rng-replay").addEventListener("input", (e) => {
      stopReplayPlayback();
      setReplayFrame(parseInt(e.target.value, 10));
    });
    $("sel-replay-speed").addEventListener("change", (e) => {
      state.replay.speedMs = parseInt(e.target.value, 10) || 650;
      if (state.replay.playing) {
        stopReplayPlayback();
        toggleReplayPlayback();
      }
    });

    // Editor controls
    $("btn-ed-resize").addEventListener("click", () => {
      resizeEditorGrid($("ed-rows").value, $("ed-cols").value);
    });
    $("btn-ed-4x4").addEventListener("click", () => loadEditorTemplate(4));
    $("btn-ed-8x8").addEventListener("click", () => loadEditorTemplate(8));
    $("btn-ed-copy-cur").addEventListener("click", copyCurrentMapToEditor);
    $("btn-ed-save").addEventListener("click", saveEditorMapAction);

    document.querySelectorAll(".brush-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.editor.brush = btn.dataset.brush;
        document.querySelectorAll(".brush-btn").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    $("chk-ed-weights").addEventListener("change", (e) => {
      state.editor.useWeights = e.target.checked;
      $("ed-weight-input-row").classList.toggle("hidden", !e.target.checked);
      renderEditorGrid();
    });

    // ResizeObserver for crisp Retina Canvas scaling
    const wrap = $("canvas-wrap");
    if (window.ResizeObserver && wrap) {
      const ro = new ResizeObserver(() => requestCanvasResize());
      ro.observe(wrap);
    }
    window.addEventListener("resize", () => requestCanvasResize());
  }

  // -------------------- Bootstrapping --------------------
  async function init() {
    bindEvents();
    syncCanvasSize();
    startAnimationLoop();
    await refreshCatalogOnly();
    await fetchInitialState();
    connectSSE();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
