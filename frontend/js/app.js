(() => {
  "use strict";

  // 支持同源托管 (:5000) 与独立静态部署 (如 :8080 / file:// / ?api=http://host:5000)
  const API_BASE = (() => {
    const q = new URLSearchParams(window.location.search).get("api");
    if (q) return q.replace(/\/+$/, "");
    const isSameFlask =
      window.location.protocol.startsWith("http") &&
      (window.location.port === "5000" || window.location.port === "");
    return isSameFlask ? "" : "http://127.0.0.1:5000";
  })();

  // ==================== Scene Metadata ====================
  const SCENES = {
    elevator: {
      cam: "CAM-01",
      short: "电梯入梯",
      label: "电梯轿厢入梯监控",
      level: "P1",
      verifyTip: "elevator: 启用 count_riders 判定违规双载",
      defaultImgsz: 640,
      modelFallback: "weights/scene_a_best.pt"
    },
    night: {
      cam: "CAM-02",
      short: "夜间暗光",
      label: "夜间低照度楼道/车棚",
      level: "P1",
      verifyTip: "night: 启用 count_riders 判定违规双载",
      defaultImgsz: 640,
      modelFallback: "weights/scene_night_best.pt"
    },
    fire: {
      cam: "CAM-03",
      short: "消防明火",
      label: "充电棚明火烟雾监控",
      level: "P0",
      verifyTip: "fire: 启用 verify_roi 二级分类过滤假火",
      defaultImgsz: 640,
      modelFallback: "weights/scene_b_best.pt"
    },
    riding: {
      cam: "CAM-04",
      short: "骑行头盔",
      label: "校门/主干道头盔抓拍",
      level: "P2",
      verifyTip: "riding: 当前场景以高分辨率小目标检测为主",
      defaultImgsz: 960,
      modelFallback: "weights/scene_c_best.pt"
    }
  };

  const RISK_COLORS = {
    P0: "#ff3b5c",
    P1: "#ff9f1c",
    P2: "#facc15",
    INFO: "#10b981"
  };

  const RISK_NAMES = {
    P0: "P0 紧急",
    P1: "P1 高危",
    P2: "P2 违规",
    INFO: "安全正常"
  };

  const CLASS_CN = {
    ebike: "电动自行车",
    bicycle: "普通自行车",
    fire: "明火",
    smoke: "烟雾",
    helmet: "戴头盔",
    no_helmet: "未戴头盔"
  };

  // ==================== App State ====================
  const state = {
    scene: "elevator",
    mode: "image",        // image | video | camera
    overlay: "hud",       // hud | backend
    conf: 0.35,
    verify: false,
    audio: false,
    demoMode: false,
    health: null,
    selectedImageFile: null,
    selectedVideoFile: null,
    lastResponse: null,
    lastAnnotatedUrl: null,
    lastSourceType: null, // img | video | demo
    latencies: [],
    alerts: [],           // cumulative { id, time, scene, level, type, confidence, description, isDemo }
    sceneAlertCounts: { elevator: 0, night: 0, fire: 0, riding: 0 },
    alertFilter: "ALL",
    camStream: null,
    camLoopActive: false,
    camBusy: false,
    demoTimer: null,
    audioCtx: null
  };

  // ==================== DOM Refs ====================
  const $ = (id) => document.getElementById(id);
  const dom = {
    engineStatus: $("engineStatus"),
    modeBadge: $("modeBadge"),
    verifyBadge: $("verifyBadge"),
    liveClock: $("liveClock"),
    btnDemoMode: $("btnDemoMode"),
    nodeList: $("nodeList"),
    onlineNodesText: $("onlineNodesText"),
    imageInput: $("imageInput"),
    videoInput: $("videoInput"),
    btnChooseImage: $("btnChooseImage"),
    btnRunImage: $("btnRunImage"),
    btnChooseVideo: $("btnChooseVideo"),
    btnRunVideo: $("btnRunVideo"),
    videoFileHint: $("videoFileHint"),
    btnStartCam: $("btnStartCam"),
    btnStopCam: $("btnStopCam"),
    actionsImage: $("actionsImage"),
    actionsVideo: $("actionsVideo"),
    actionsCamera: $("actionsCamera"),
    confSlider: $("confSlider"),
    confValue: $("confValue"),
    verifyToggle: $("verifyToggle"),
    verifyHelper: $("verifyHelper"),
    audioToggle: $("audioToggle"),
    sparkAvg: $("sparkAvg"),
    sparkSvg: $("sparkSvg"),
    kpiLatency: $("kpiLatency"),
    kpiRealtimeTag: $("kpiRealtimeTag"),
    kpiFps: $("kpiFps"),
    kpiImgszTag: $("kpiImgszTag"),
    kpiCount: $("kpiCount"),
    kpiBackendTag: $("kpiBackendTag"),
    kpiRisk: $("kpiRisk"),
    kpiRiskCard: $("kpiRiskCard"),
    kpiAlertCount: $("kpiAlertCount"),
    recDot: $("recDot"),
    vpCamId: $("vpCamId"),
    vpSceneLabel: $("vpSceneLabel"),
    vpMeta: $("vpMeta"),
    demoWatermark: $("demoWatermark"),
    viewportStage: $("viewportStage"),
    previewImg: $("previewImg"),
    backendImg: $("backendImg"),
    camVideo: $("camVideo"),
    resultVideo: $("resultVideo"),
    hudCanvas: $("hudCanvas"),
    emptyState: $("emptyState"),
    scanOverlay: $("scanOverlay"),
    scanText: $("scanText"),
    tabTargetCnt: $("tabTargetCnt"),
    reqSummary: $("reqSummary"),
    btnCopyJson: $("btnCopyJson"),
    detTableBody: $("detTableBody"),
    jsonPre: $("jsonPre"),
    totalAlertBadge: $("totalAlertBadge"),
    cntP0: $("cntP0"),
    cntP1: $("cntP1"),
    cntP2: $("cntP2"),
    distP0: $("distP0"),
    distP1: $("distP1"),
    distP2: $("distP2"),
    alertFeed: $("alertFeed"),
    btnExportAlerts: $("btnExportAlerts"),
    btnClearAlerts: $("btnClearAlerts"),
    toast: $("toast")
  };

  // ==================== Helpers ====================
  function showToast(msg, isErr = false) {
    dom.toast.textContent = msg;
    dom.toast.className = "toast show" + (isErr ? " err" : "");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { dom.toast.className = "toast"; }, 2600);
  }

  function nowTime() {
    return new Date().toLocaleTimeString("zh-CN", { hour12: false });
  }

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightJson(obj) {
    const raw = escHtml(JSON.stringify(obj, null, 2));
    return raw.replace(
      /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
      (m) => {
        if (/^"/.test(m)) return /:$/.test(m) ? `<span class="jk">${m}</span>` : `<span class="js">${m}</span>`;
        if (/true|false/.test(m)) return `<span class="jb">${m}</span>`;
        if (/null/.test(m)) return `<span class="jl">${m}</span>`;
        return `<span class="jn">${m}</span>`;
      }
    );
  }

  function playAlertTone(level) {
    if (!state.audio) return;
    if (level !== "P0" && level !== "P1") return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!state.audioCtx) state.audioCtx = new AC();
      const ctx = state.audioCtx;
      if (ctx.state === "suspended") ctx.resume();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = level === "P0" ? "sawtooth" : "triangle";
      osc.frequency.setValueAtTime(level === "P0" ? 880 : 620, ctx.currentTime);
      gain.gain.setValueAtTime(0.06, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + (level === "P0" ? 0.35 : 0.22));
      osc.connect(gain).connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + (level === "P0" ? 0.36 : 0.24));
    } catch (_) { /* ignore audio errors */ }
  }

  function updateClock() {
    dom.liveClock.textContent = nowTime();
  }
  updateClock();
  setInterval(updateClock, 1000);

  function setLoading(show, text = "正在调用 Flask 推理引擎...") {
    dom.scanText.textContent = text;
    dom.scanOverlay.classList.toggle("show", show);
  }

  // ==================== Health Poll ====================
  async function fetchHealth() {
    try {
      const res = await fetch(`${API_BASE}/api/health`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.health = data;
      dom.engineStatus.className = "status-pill online";
      dom.engineStatus.innerHTML = `<span class="dot"></span>Flask 在线 :5000`;

      if (data.mock_mode) {
        dom.modeBadge.className = "status-pill mock";
        dom.modeBadge.textContent = "Mock 占位权重";
      } else {
        dom.modeBadge.className = "status-pill real";
        dom.modeBadge.textContent = "真实训练权重";
      }

      if (data.verify_enabled) {
        dom.verifyBadge.className = "status-pill verify-on";
        dom.verifyBadge.textContent = "二级复核已挂载";
      } else {
        dom.verifyBadge.className = "status-pill";
        dom.verifyBadge.textContent = "二级复核未挂载";
      }
      dom.onlineNodesText.textContent = `${Object.keys(data.scenes || {}).length}/4`;
    } catch (_) {
      state.health = null;
      dom.engineStatus.className = "status-pill offline";
      dom.engineStatus.innerHTML = `<span class="dot"></span>Flask 离线`;
      dom.modeBadge.className = "status-pill";
      dom.modeBadge.textContent = "后端未连接";
      dom.verifyBadge.className = "status-pill";
      dom.verifyBadge.textContent = "复核不可用";
      dom.onlineNodesText.textContent = "0/4";
    }
    renderNodeList();
    updateViewportHeader();
  }

  // ==================== Scene Nodes Rendering ====================
  function renderNodeList() {
    const scenesMeta = state.health?.scenes || {};
    dom.nodeList.innerHTML = Object.entries(SCENES).map(([key, info]) => {
      const m = scenesMeta[key];
      const modelFile = m?.model_file || info.modelFallback;
      const shortFile = modelFile.split("/").pop();
      const backend = m?.backend || (state.demoMode ? "demo" : "offline");
      const imgsz = m?.imgsz || info.defaultImgsz;
      const cnt = state.sceneAlertCounts[key] || 0;
      return `
        <div class="node-card ${state.scene === key ? "active" : ""}" data-scene="${key}">
          <div class="node-top">
            <span class="node-name"><span class="cam-id">${info.cam}</span>${info.short}</span>
            <span class="node-count ${cnt > 0 ? "has-alert" : ""}">${cnt} 告警</span>
          </div>
          <div class="node-meta">
            <span class="node-file" title="${escHtml(modelFile)}">${escHtml(shortFile)} · ${imgsz}</span>
            <span class="badge-backend ${escHtml(backend)}">${escHtml(backend === "pytorch_mock" ? "MOCK" : backend.toUpperCase())}</span>
          </div>
        </div>
      `;
    }).join("");

    dom.nodeList.querySelectorAll(".node-card").forEach((el) => {
      el.addEventListener("click", () => selectScene(el.dataset.scene));
    });
  }

  function updateViewportHeader() {
    const info = SCENES[state.scene];
    const m = state.health?.scenes?.[state.scene];
    dom.vpCamId.textContent = info.cam;
    dom.vpSceneLabel.textContent = info.label;
    dom.verifyHelper.textContent = info.verifyTip;
    const modelName = state.demoMode ? "demo_simulated" : (m?.model_file || info.modelFallback);
    const imgsz = m?.imgsz || info.defaultImgsz;
    dom.kpiImgszTag.textContent = `imgsz=${imgsz}`;
    dom.kpiBackendTag.textContent = state.demoMode ? "SIMULATED" : (m?.backend || "offline").toUpperCase();
    const resStr = dom.previewImg.naturalWidth ? `${dom.previewImg.naturalWidth}×${dom.previewImg.naturalHeight}` : "1280×720";
    dom.vpMeta.textContent = `scene=${state.scene} · ${modelName} · ${resStr}`;
    dom.demoWatermark.classList.toggle("show", state.demoMode);
  }

  function selectScene(scene) {
    if (!SCENES[scene]) return;
    state.scene = scene;
    document.querySelectorAll(".scene-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.scene === scene);
    });
    renderNodeList();
    updateViewportHeader();
    if (state.demoMode) {
      runDemoFrame();
    } else if (state.mode === "image" && state.selectedImageFile) {
      runImageDetect();
    }
  }

  // ==================== Mode Switching ====================
  function setMode(mode) {
    if (state.mode === "camera" && mode !== "camera") stopCamera();
    state.mode = mode;
    document.querySelectorAll(".mode-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
    dom.actionsImage.style.display = mode === "image" ? "flex" : "none";
    dom.actionsVideo.style.display = mode === "video" ? "flex" : "none";
    dom.actionsCamera.style.display = mode === "camera" ? "flex" : "none";
    updateMediaVisibility();
  }

  function updateMediaVisibility() {
    dom.previewImg.style.display = "none";
    dom.backendImg.style.display = "none";
    dom.camVideo.style.display = "none";
    dom.resultVideo.style.display = "none";
    dom.emptyState.style.display = "none";

    if (state.mode === "camera") {
      if (state.camLoopActive) {
        dom.camVideo.style.display = "block";
      } else {
        dom.emptyState.style.display = "flex";
        clearHudCanvas();
      }
      return;
    }

    if (state.mode === "video") {
      if (dom.resultVideo.src) {
        dom.resultVideo.style.display = "block";
      } else {
        dom.emptyState.style.display = "flex";
      }
      clearHudCanvas();
      return;
    }

    // image mode
    const hasImg = Boolean(dom.previewImg.src);
    if (!hasImg) {
      dom.emptyState.style.display = "flex";
      clearHudCanvas();
      return;
    }
    if (state.overlay === "backend" && state.lastAnnotatedUrl && !state.demoMode) {
      dom.backendImg.src = state.lastAnnotatedUrl;
      dom.backendImg.style.display = "block";
      clearHudCanvas();
    } else {
      dom.previewImg.style.display = "block";
      drawHudDetections(state.lastResponse?.detections || []);
    }
  }

  // ==================== Canvas HUD Drawing ====================
  function clearHudCanvas() {
    const ctx = dom.hudCanvas.getContext("2d");
    const rect = dom.viewportStage.getBoundingClientRect();
    dom.hudCanvas.width = Math.max(1, Math.round(rect.width));
    dom.hudCanvas.height = Math.max(1, Math.round(rect.height));
    ctx.clearRect(0, 0, dom.hudCanvas.width, dom.hudCanvas.height);
  }

  function getRenderedMediaRect() {
    const wrapRect = dom.hudCanvas.getBoundingClientRect();
    let el = null;
    let natW = 0, natH = 0;

    if (state.mode === "camera" && state.camLoopActive && dom.camVideo.videoWidth) {
      el = dom.camVideo;
      natW = dom.camVideo.videoWidth;
      natH = dom.camVideo.videoHeight;
    } else if (dom.previewImg.style.display === "block" && dom.previewImg.naturalWidth) {
      el = dom.previewImg;
      natW = dom.previewImg.naturalWidth;
      natH = dom.previewImg.naturalHeight;
    }
    if (!el || !natW || !natH) return null;

    const r = el.getBoundingClientRect();
    const elRatio = r.width / r.height;
    const natRatio = natW / natH;
    let drawW = r.width, drawH = r.height, offX = r.left - wrapRect.left, offY = r.top - wrapRect.top;
    if (natRatio > elRatio) {
      drawH = r.width / natRatio;
      offY += (r.height - drawH) / 2;
    } else {
      drawW = r.height * natRatio;
      offX += (r.width - drawW) / 2;
    }
    return { x: offX, y: offY, w: drawW, h: drawH, natW, natH };
  }

  function drawHudDetections(detections) {
    const dpr = window.devicePixelRatio || 1;
    const rect = dom.hudCanvas.getBoundingClientRect();
    dom.hudCanvas.width = Math.max(1, Math.round(rect.width * dpr));
    dom.hudCanvas.height = Math.max(1, Math.round(rect.height * dpr));
    const ctx = dom.hudCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (state.overlay !== "hud" && state.mode === "image" && !state.demoMode) return;
    if (!detections || !detections.length) return;

    const mr = getRenderedMediaRect();
    if (!mr) return;

    const sx = mr.w / mr.natW;
    const sy = mr.h / mr.natH;

    detections.forEach((d) => {
      if (!d.bbox_xyxy || d.bbox_xyxy.length !== 4) return;
      const [bx1, by1, bx2, by2] = d.bbox_xyxy;
      const x = mr.x + bx1 * sx;
      const y = mr.y + by1 * sy;
      const w = (bx2 - bx1) * sx;
      const h = (by2 - by1) * sy;
      const color = RISK_COLORS[d.level] || "#38bdf8";

      ctx.save();
      // Subtle translucent fill
      ctx.fillStyle = color + "1a";
      ctx.fillRect(x, y, w, h);

      // Thin main outline
      ctx.strokeStyle = color + "bb";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, w, h);

      // Glowing tactical corner brackets
      const cLen = Math.min(18, Math.max(8, Math.min(w, h) * 0.24));
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.8;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      // TL
      ctx.moveTo(x, y + cLen); ctx.lineTo(x, y); ctx.lineTo(x + cLen, y);
      // TR
      ctx.moveTo(x + w - cLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cLen);
      // BL
      ctx.moveTo(x, y + h - cLen); ctx.lineTo(x, y + h); ctx.lineTo(x + cLen, y + h);
      // BR
      ctx.moveTo(x + w - cLen, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - cLen);
      ctx.stroke();

      // Label pill
      ctx.shadowBlur = 0;
      const cn = CLASS_CN[d.class_name] || d.class_name;
      let label = `${cn} ${(d.confidence * 100).toFixed(0)}% · ${d.level}`;
      if (d.verified === true) label += ` · 已复核 ${d.verify_score ?? ""}`;
      if (typeof d.riders_count === "number" && d.riders_count >= 2) label += ` · 双载${d.riders_count}人`;

      ctx.font = `600 11.5px ${getComputedStyle(document.body).fontFamily}`;
      const tw = ctx.measureText(label).width;
      const px = Math.max(mr.x + 2, Math.min(x, mr.x + mr.w - tw - 16));
      const py = y - 24 >= mr.y ? y - 24 : y + 4;

      ctx.fillStyle = "rgba(6, 11, 22, 0.88)";
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      roundRect(ctx, px, py, tw + 14, 20, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.fillText(label, px + 7, py + 14);
      ctx.restore();
    });
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  window.addEventListener("resize", () => {
    if (state.mode === "image" && dom.previewImg.style.display === "block") {
      drawHudDetections(state.lastResponse?.detections || []);
    } else if (state.mode === "camera" && state.camLoopActive) {
      drawHudDetections(state.lastResponse?.detections || []);
    }
  });

  // ==================== Response Rendering ====================
  function applyInferenceResult(resp, isDemo = false) {
    state.lastResponse = resp;
    const ms = Number(resp.inference_ms ?? resp.avg_inference_ms ?? 0);
    const fps = Number(resp.fps_estimate ?? resp.avg_fps ?? (ms > 0 ? 1000 / ms : 0));
    const detections = resp.detections || [];
    const alerts = resp.alerts || [];

    // Latency sparkline
    if (ms > 0) {
      state.latencies.push(ms);
      if (state.latencies.length > 20) state.latencies.shift();
      renderSparkline();
    }

    // KPIs
    dom.kpiLatency.textContent = ms ? ms.toFixed(1) : "--";
    dom.kpiFps.textContent = fps ? fps.toFixed(1) : "--";
    dom.kpiRealtimeTag.className = "kpi-tag " + (ms <= 33.3 ? "ok" : ms <= 60 ? "warn" : "crit");
    dom.kpiRealtimeTag.textContent = ms <= 33.3 ? "<33ms 实时达标" : ms <= 60 ? "接近实时" : "延迟偏高";
    dom.kpiCount.textContent = detections.length;
    dom.kpiAlertCount.textContent = `${alerts.length} alerts`;

    // Highest risk
    const rank = { P0: 3, P1: 2, P2: 1, INFO: 0 };
    let topLevel = "INFO";
    [...detections, ...alerts].forEach((x) => {
      if ((rank[x.level] || 0) > (rank[topLevel] || 0)) topLevel = x.level;
    });
    dom.kpiRisk.textContent = RISK_NAMES[topLevel] || "安全正常";
    dom.kpiRisk.style.color = RISK_COLORS[topLevel] || "#10b981";
    dom.kpiRiskCard.className = "kpi-card risk-" + topLevel;

    // Annotated image
    if (resp.annotated_image_base64) {
      state.lastAnnotatedUrl = resp.annotated_image_base64;
    }

    // Targets table
    dom.tabTargetCnt.textContent = `(${detections.length})`;
    if (!detections.length) {
      dom.detTableBody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:26px;">当前帧未检出目标</td></tr>`;
    } else {
      dom.detTableBody.innerHTML = detections.map((d, i) => {
        const cn = CLASS_CN[d.class_name] || d.class_name;
        const pct = Math.round((d.confidence || 0) * 100);
        const col = RISK_COLORS[d.level] || "#38bdf8";
        const extra = [];
        if (d.verified === true) extra.push(`<span style="color:#6ee7b7;">已复核 (${d.verify_score ?? "--"})</span>`);
        if (typeof d.riders_count === "number") {
          const rcCol = d.riders_count >= 2 ? "var(--p2)" : "var(--text-secondary)";
          extra.push(`<span style="color:${rcCol};">骑行 ${d.riders_count} 人</span>`);
        }
        return `
          <tr>
            <td class="num">${i + 1}</td>
            <td><strong>${escHtml(cn)}</strong> <span style="color:var(--text-muted);font-size:10.5px;">${escHtml(d.class_name)}</span></td>
            <td><span class="lvl-dot ${escHtml(d.level)}">${escHtml(d.level)}</span></td>
            <td>
              <span class="conf-bar-wrap">
                <span class="conf-track"><span class="conf-fill" style="width:${pct}%;background:${col};"></span></span>
                <span class="num">${pct}%</span>
              </span>
            </td>
            <td class="num" style="font-size:11px;color:var(--text-secondary);">[${(d.bbox_xyxy || []).join(", ")}]</td>
            <td style="font-size:11px;">${extra.join(" · ") || "--"}</td>
          </tr>
        `;
      }).join("");
    }

    // Raw JSON (trim giant base64 string for readability)
    const displayJson = { ...resp };
    if (displayJson.annotated_image_base64) {
      displayJson.annotated_image_base64 = `[data:image/jpeg;base64,... ${displayJson.annotated_image_base64.length} chars]`;
    }
    dom.jsonPre.innerHTML = highlightJson(displayJson);
    dom.reqSummary.textContent = `${isDemo ? "[演示模拟] " : ""}code=${resp.code} · ${ms.toFixed(1)}ms · ${nowTime()}`;

    // Push alerts into timeline (avoid flooding camera mode duplicates too aggressively)
    if (alerts.length) {
      let played = false;
      alerts.forEach((a) => {
        if (!["P0", "P1", "P2"].includes(a.level)) return;
        state.alerts.unshift({
          id: `${Date.now()}-${Math.random().toString(16).slice(2, 6)}`,
          time: nowTime(),
          scene: resp.scene || state.scene,
          level: a.level,
          type: a.type,
          confidence: a.confidence,
          description: a.description,
          isDemo
        });
        state.sceneAlertCounts[resp.scene || state.scene] = (state.sceneAlertCounts[resp.scene || state.scene] || 0) + 1;
        if (!played && (a.level === "P0" || a.level === "P1")) {
          playAlertTone(a.level);
          played = true;
        }
      });
      if (state.alerts.length > 100) state.alerts = state.alerts.slice(0, 100);
      renderAlerts();
      renderNodeList();
    }

    // Draw overlay
    if (state.mode === "camera" && state.camLoopActive) {
      drawHudDetections(detections);
    } else if (state.mode === "image") {
      updateMediaVisibility();
    }
    updateViewportHeader();
  }

  function renderSparkline() {
    const arr = state.latencies;
    if (!arr.length) return;
    const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
    dom.sparkAvg.textContent = `均值 ${avg.toFixed(1)} ms`;

    const w = 240, h = 66, pad = 6;
    const maxV = Math.max(35, ...arr) * 1.12;
    const minV = 0;
    const pts = arr.map((v, i) => {
      const x = arr.length === 1 ? w / 2 : pad + (i / (arr.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - minV) / (maxV - minV)) * (h - pad * 2);
      return [x, y];
    });
    const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const areaD = `${lineD} L${pts[pts.length - 1][0].toFixed(1)},${h - pad} L${pts[0][0].toFixed(1)},${h - pad} Z`;
    const y33 = h - pad - (33.3 / maxV) * (h - pad * 2);

    dom.sparkSvg.innerHTML = `
      <defs>
        <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.35"/>
          <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      <line x1="0" y1="${y33.toFixed(1)}" x2="${w}" y2="${y33.toFixed(1)}" stroke="rgba(16,185,129,0.4)" stroke-dasharray="3 3" stroke-width="1"/>
      <text x="5" y="${Math.max(10, y33 - 2).toFixed(1)}" fill="#6ee7b7" font-size="8.5" font-family="monospace">33ms (30FPS)</text>
      <path d="${areaD}" fill="url(#sg)"/>
      <path d="${lineD}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      ${pts.map((p, i) => i === pts.length - 1 ? `<circle cx="${p[0]}" cy="${p[1]}" r="3.2" fill="#38bdf8" stroke="#fff" stroke-width="1"/>` : "").join("")}
    `;
  }

  function renderAlerts() {
    let p0 = 0, p1 = 0, p2 = 0;
    state.alerts.forEach((a) => {
      if (a.level === "P0") p0++;
      else if (a.level === "P1") p1++;
      else if (a.level === "P2") p2++;
    });
    const total = p0 + p1 + p2;
    dom.cntP0.textContent = p0;
    dom.cntP1.textContent = p1;
    dom.cntP2.textContent = p2;
    dom.totalAlertBadge.textContent = `累计 ${total}`;
    dom.distP0.style.width = total ? `${(p0 / total) * 100}%` : "0%";
    dom.distP1.style.width = total ? `${(p1 / total) * 100}%` : "0%";
    dom.distP2.style.width = total ? `${(p2 / total) * 100}%` : "0%";

    const filtered = state.alertFilter === "ALL"
      ? state.alerts
      : state.alerts.filter((a) => a.level === state.alertFilter);

    if (!filtered.length) {
      dom.alertFeed.innerHTML = `<div class="alert-empty">暂无 ${state.alertFilter === "ALL" ? "" : state.alertFilter + " "}告警记录</div>`;
      return;
    }

    dom.alertFeed.innerHTML = filtered.map((a) => {
      const sInfo = SCENES[a.scene] || { cam: "CAM-?", short: a.scene };
      return `
        <div class="alert-item ${escHtml(a.level)}">
          <div class="alert-top">
            <span class="lvl-dot ${escHtml(a.level)}">${escHtml(a.level)}</span>
            <span class="alert-scene">${sInfo.cam} · ${escHtml(sInfo.short)}${a.isDemo ? " · 模拟" : ""}</span>
          </div>
          <div class="alert-desc">${escHtml(a.description)}</div>
          <div class="alert-meta">
            <span>${escHtml(a.time)}</span>
            <span>conf=${Number(a.confidence || 0).toFixed(3)}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  // ==================== Image Detection ====================
  function loadImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showToast("请上传有效的图片文件", true);
      return;
    }
    if (state.demoMode) setDemoMode(false);
    setMode("image");
    state.selectedImageFile = file;
    state.lastAnnotatedUrl = null;
    dom.btnRunImage.disabled = false;

    const url = URL.createObjectURL(file);
    dom.previewImg.onload = () => {
      updateMediaVisibility();
      updateViewportHeader();
      runImageDetect();
    };
    dom.previewImg.src = url;
  }

  async function runImageDetect() {
    if (state.demoMode) {
      runDemoFrame();
      return;
    }
    if (!state.selectedImageFile) return;
    setLoading(true, `正在调用 /api/detect (${state.scene})...`);
    dom.recDot.classList.add("live");
    try {
      const fd = new FormData();
      fd.append("file", state.selectedImageFile);
      fd.append("scene", state.scene);
      fd.append("conf", state.conf.toFixed(2));
      fd.append("verify", String(state.verify));
      fd.append("return_image", state.overlay === "backend" ? "true" : "false");

      const r = await fetch(`${API_BASE}/api/detect`, { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok || data.code !== 200) {
        throw new Error(data.message || `HTTP ${r.status}`);
      }
      applyInferenceResult(data, false);
    } catch (err) {
      showToast(`推理失败: ${err.message}（可点击右上角「离线演示模式」预览）`, true);
    } finally {
      setLoading(false);
      dom.recDot.classList.remove("live");
    }
  }

  // ==================== Video Analysis ====================
  function loadVideoFile(file) {
    if (!file || !file.type.startsWith("video/")) {
      showToast("请上传有效的视频文件 (MP4/WebM)", true);
      return;
    }
    if (state.demoMode) setDemoMode(false);
    setMode("video");
    state.selectedVideoFile = file;
    dom.btnRunVideo.disabled = false;
    dom.videoFileHint.textContent = `已选: ${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)`;
    dom.resultVideo.src = URL.createObjectURL(file);
    updateMediaVisibility();
  }

  async function runVideoDetect() {
    if (!state.selectedVideoFile) return;
    setLoading(true, `正在逐帧分析视频 (${state.scene})，请稍候...`);
    dom.recDot.classList.add("live");
    try {
      const fd = new FormData();
      fd.append("file", state.selectedVideoFile);
      fd.append("scene", state.scene);
      fd.append("conf", state.conf.toFixed(2));
      fd.append("verify", String(state.verify));

      const r = await fetch(`${API_BASE}/api/detect/video`, { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok || data.code !== 200) {
        throw new Error(data.message || `HTTP ${r.status}`);
      }
      if (data.output_video_url) {
        const vidUrl = data.output_video_url.startsWith("http")
          ? data.output_video_url
          : `${API_BASE}${data.output_video_url}`;
        dom.resultVideo.src = vidUrl;
        dom.resultVideo.load();
      }
      applyInferenceResult({
        ...data,
        inference_ms: data.avg_inference_ms,
        fps_estimate: data.avg_fps,
        detections: []
      }, false);
      updateMediaVisibility();
      showToast(`视频分析完成：${data.total_frames} 帧，平均 ${data.avg_fps} FPS`);
    } catch (err) {
      showToast(`视频分析失败: ${err.message}`, true);
    } finally {
      setLoading(false);
      dom.recDot.classList.remove("live");
    }
  }

  // ==================== Live Camera Mode ====================
  async function startCamera() {
    if (state.demoMode) setDemoMode(false);
    if (!navigator.mediaDevices?.getUserMedia) {
      showToast("当前浏览器不支持摄像头采集（需 localhost 或 HTTPS）", true);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      state.camStream = stream;
      dom.camVideo.srcObject = stream;
      await dom.camVideo.play();
      state.camLoopActive = true;
      dom.btnStartCam.disabled = true;
      dom.btnStopCam.disabled = false;
      dom.recDot.classList.add("live");
      updateMediaVisibility();
      cameraLoop();
    } catch (err) {
      showToast(`无法开启摄像头: ${err.message}`, true);
    }
  }

  function stopCamera() {
    state.camLoopActive = false;
    state.camBusy = false;
    if (state.camStream) {
      state.camStream.getTracks().forEach((t) => t.stop());
      state.camStream = null;
    }
    dom.camVideo.srcObject = null;
    dom.btnStartCam.disabled = false;
    dom.btnStopCam.disabled = true;
    dom.recDot.classList.remove("live");
    updateMediaVisibility();
  }

  const offscreenCanvas = document.createElement("canvas");
  async function cameraLoop() {
    if (!state.camLoopActive) return;
    if (!state.camBusy && dom.camVideo.videoWidth > 0) {
      state.camBusy = true;
      try {
        offscreenCanvas.width = dom.camVideo.videoWidth;
        offscreenCanvas.height = dom.camVideo.videoHeight;
        offscreenCanvas.getContext("2d").drawImage(dom.camVideo, 0, 0);
        const blob = await new Promise((res) => offscreenCanvas.toBlob(res, "image/jpeg", 0.78));
        if (blob && state.camLoopActive) {
          const fd = new FormData();
          fd.append("file", blob, "frame.jpg");
          fd.append("scene", state.scene);
          fd.append("conf", state.conf.toFixed(2));
          fd.append("verify", String(state.verify));
          fd.append("return_image", "false");
          const r = await fetch(`${API_BASE}/api/detect`, { method: "POST", body: fd });
          if (r.ok) {
            const data = await r.json();
            if (data.code === 200) applyInferenceResult(data, false);
          }
        }
      } catch (_) { /* skip dropped frame */ }
      finally { state.camBusy = false; }
    }
    setTimeout(cameraLoop, 180);
  }

  // ==================== Offline Demo Simulator ====================
  function makeDemoFrameDataUrl(scene) {
    const c = document.createElement("canvas");
    c.width = 1280;
    c.height = 720;
    const ctx = c.getContext("2d");

    // Scene background
    const bgMap = {
      elevator: ["#111c30", "#08101f"],
      night: ["#070b14", "#02040a"],
      fire: ["#1a1219", "#0a0810"],
      riding: ["#112030", "#08111c"]
    };
    const [c1, c2] = bgMap[scene] || bgMap.elevator;
    const g = ctx.createLinearGradient(0, 0, 0, 720);
    g.addColorStop(0, c1);
    g.addColorStop(1, c2);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 1280, 720);

    // Subtle perspective grid floor
    ctx.strokeStyle = scene === "fire" ? "rgba(255,100,80,0.12)" : "rgba(56,189,248,0.12)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= 1280; x += 80) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 720); ctx.stroke();
    }
    for (let y = 0; y <= 720; y += 80) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(1280, y); ctx.stroke();
    }

    // Scene stylized surveillance silhouettes
    if (scene === "elevator" || scene === "night") {
      // Elevator/corridor frame
      ctx.strokeStyle = "rgba(148,163,184,0.22)";
      ctx.lineWidth = 3;
      ctx.strokeRect(210, 60, 860, 600);
      ctx.fillStyle = scene === "night" ? "rgba(30,41,59,0.26)" : "rgba(51,65,85,0.25)";
      ctx.fillRect(210, 60, 860, 600);
      // Ebike silhouette
      ctx.fillStyle = scene === "night" ? "rgba(148,163,184,0.18)" : "rgba(125,211,252,0.22)";
      roundRect(ctx, 370, 320, 270, 230, 24); ctx.fill();
      ctx.fillStyle = "rgba(15,23,42,0.7)";
      ctx.beginPath(); ctx.arc(430, 520, 44, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(585, 520, 44, 0, Math.PI * 2); ctx.fill();
      // Bicycle contrast silhouette
      if (scene === "elevator") {
        ctx.strokeStyle = "rgba(16,185,129,0.38)";
        ctx.lineWidth = 4;
        ctx.beginPath(); ctx.arc(820, 510, 46, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.arc(970, 510, 46, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(820, 510); ctx.lineTo(895, 420); ctx.lineTo(970, 510); ctx.lineTo(820, 510); ctx.stroke();
      }
    } else if (scene === "fire") {
      // Flame glow
      const fg = ctx.createRadialGradient(570, 420, 12, 570, 420, 180);
      fg.addColorStop(0, "rgba(255,240,120,0.85)");
      fg.addColorStop(0.35, "rgba(255,90,40,0.55)");
      fg.addColorStop(1, "rgba(255,40,60,0)");
      ctx.fillStyle = fg;
      ctx.fillRect(360, 200, 420, 380);
      // Smoke plume
      const sg = ctx.createRadialGradient(780, 260, 20, 780, 260, 190);
      sg.addColorStop(0, "rgba(180,190,210,0.42)");
      sg.addColorStop(1, "rgba(120,130,150,0)");
      ctx.fillStyle = sg;
      ctx.fillRect(580, 80, 400, 340);
    } else if (scene === "riding") {
      // Road lane lines
      ctx.strokeStyle = "rgba(250,204,21,0.28)";
      ctx.lineWidth = 5;
      ctx.setLineDash([28, 22]);
      ctx.beginPath(); ctx.moveTo(0, 560); ctx.lineTo(1280, 560); ctx.stroke();
      ctx.setLineDash([]);
      // Rider silhouettes
      [[430, 240, "#ffdd57"], [800, 250, "#10b981"]].forEach(([cx, cy, col]) => {
        ctx.fillStyle = "rgba(148,163,184,0.26)";
        ctx.beginPath(); ctx.ellipse(cx, cy + 160, 52, 95, 0, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = col + "55";
        ctx.beginPath(); ctx.arc(cx, cy, 34, 0, Math.PI * 2); ctx.fill();
      });
    }

    // Surveillance corner stamp
    ctx.fillStyle = "rgba(226,232,240,0.55)";
    ctx.font = "600 18px monospace";
    ctx.fillText(`${SCENES[scene].cam}  SIMULATION FEED  ${nowTime()}`, 32, 42);
    return c.toDataURL("image/jpeg", 0.88);
  }

  function buildDemoResponse(scene) {
    const jitter = () => (Math.random() - 0.5) * 16;
    const ms = { elevator: 8.4, night: 9.2, fire: 10.1, riding: 14.3 }[scene] + (Math.random() * 2.2 - 0.8);
    if (scene === "elevator") {
      const dets = [
        { class_id: 0, class_name: "ebike", confidence: 0.924, bbox_xyxy: [345 + jitter(), 295, 658 + jitter(), 578], level: "P1", ...(state.verify ? { riders_count: 2 } : {}) },
        { class_id: 1, class_name: "bicycle", confidence: 0.812, bbox_xyxy: [765, 348, 1026, 566], level: "INFO" }
      ];
      const alerts = [
        { level: "P1", type: "ebike_detected", confidence: 0.924, description: "检测到电动自行车违规进入电梯/楼道区域（演示模拟）" }
      ];
      if (state.verify) {
        alerts.push({ level: "P2", type: "double_riding", confidence: 0.924, description: "检测到电动自行车违规双载（2 人）（演示模拟）" });
      }
      return { code: 200, message: "success (simulated)", mock_mode: true, scene, model_file: "weights/scene_a_best.pt", imgsz: 640, inference_ms: +ms.toFixed(2), fps_estimate: +(1000 / ms).toFixed(1), detections: dets, alerts };
    }
    if (scene === "night") {
      return {
        code: 200, message: "success (simulated)", mock_mode: true, scene, model_file: "weights/scene_night_best.pt", imgsz: 640,
        inference_ms: +ms.toFixed(2), fps_estimate: +(1000 / ms).toFixed(1),
        detections: [{ class_id: 0, class_name: "ebike", confidence: 0.879, bbox_xyxy: [340 + jitter(), 298, 662 + jitter(), 576], level: "P1", ...(state.verify ? { riders_count: 1 } : {}) }],
        alerts: [{ level: "P1", type: "ebike_detected", confidence: 0.879, description: "检测到电动自行车（夜间低照度专版 · 演示模拟）" }]
      };
    }
    if (scene === "fire") {
      const dets = [
        { class_id: 0, class_name: "fire", confidence: 0.896, bbox_xyxy: [460 + jitter(), 295, 678 + jitter(), 525], level: "P0", ...(state.verify ? { verified: true, verify_score: 0.964 } : {}) },
        { class_id: 1, class_name: "smoke", confidence: 0.783, bbox_xyxy: [665, 135, 915, 365], level: "P0", ...(state.verify ? { verified: true, verify_score: 0.912 } : {}) }
      ];
      return {
        code: 200, message: "success (simulated)", mock_mode: true, scene, model_file: "weights/scene_b_best.pt", imgsz: 640,
        inference_ms: +ms.toFixed(2), fps_estimate: +(1000 / ms).toFixed(1),
        detections: dets,
        alerts: [
          { level: "P0", type: "fire_detected", confidence: 0.896, description: `检测到明火核心区域${state.verify ? "（经二级复核确认）" : ""}（演示模拟）` },
          { level: "P0", type: "smoke_detected", confidence: 0.783, description: `检测到疑似烟雾扩散${state.verify ? "（经二级复核确认）" : ""}（演示模拟）` }
        ]
      };
    }
    return {
      code: 200, message: "success (simulated)", mock_mode: true, scene, model_file: "weights/scene_c_best.pt", imgsz: 960,
      inference_ms: +ms.toFixed(2), fps_estimate: +(1000 / ms).toFixed(1),
      detections: [
        { class_id: 1, class_name: "no_helmet", confidence: 0.864, bbox_xyxy: [386 + jitter(), 196, 474 + jitter(), 284], level: "P2" },
        { class_id: 0, class_name: "helmet", confidence: 0.915, bbox_xyxy: [758, 206, 842, 294], level: "INFO" }
      ],
      alerts: [{ level: "P2", type: "no_helmet_detected", confidence: 0.864, description: "检测到骑行者未佩戴安全头盔（演示模拟）" }]
    };
  }

  function runDemoFrame() {
    if (!state.demoMode) return;
    if (state.mode !== "image") setMode("image");
    const dataUrl = makeDemoFrameDataUrl(state.scene);
    dom.previewImg.onload = () => {
      const resp = buildDemoResponse(state.scene);
      applyInferenceResult(resp, true);
    };
    dom.previewImg.src = dataUrl;
  }

  function setDemoMode(on) {
    state.demoMode = on;
    dom.btnDemoMode.classList.toggle("active", on);
    dom.btnDemoMode.innerHTML = on
      ? `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="6" width="12" height="12"/></svg>退出离线演示`
      : `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>离线演示模式`;
    dom.demoWatermark.classList.toggle("show", on);
    dom.recDot.classList.toggle("live", on);
    clearInterval(state.demoTimer);
    if (on) {
      stopCamera();
      runDemoFrame();
      state.demoTimer = setInterval(runDemoFrame, 3200);
      showToast("已进入离线演示模式（右上角标记「演示模拟」，数据非真实推理）");
    } else {
      dom.recDot.classList.remove("live");
      updateViewportHeader();
      renderNodeList();
    }
  }

  // ==================== Event Bindings ====================
  document.querySelectorAll(".scene-pill").forEach((b) => {
    b.addEventListener("click", () => selectScene(b.dataset.scene));
  });

  document.querySelectorAll(".mode-tab").forEach((b) => {
    b.addEventListener("click", () => setMode(b.dataset.mode));
  });

  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.overlay = b.dataset.overlay;
      if (state.overlay === "backend" && !state.lastAnnotatedUrl && state.selectedImageFile && !state.demoMode) {
        runImageDetect();
      } else {
        updateMediaVisibility();
      }
    });
  });

  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      const target = b.dataset.tab;
      $("paneTargets").classList.toggle("active", target === "targets");
      $("paneJson").classList.toggle("active", target === "json");
    });
  });

  document.querySelectorAll(".filter-pill").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.alertFilter = b.dataset.filter;
      renderAlerts();
    });
  });

  dom.btnDemoMode.addEventListener("click", () => setDemoMode(!state.demoMode));
  dom.btnChooseImage.addEventListener("click", () => dom.imageInput.click());
  dom.imageInput.addEventListener("change", (e) => loadImageFile(e.target.files[0]));
  dom.btnRunImage.addEventListener("click", runImageDetect);

  dom.btnChooseVideo.addEventListener("click", () => dom.videoInput.click());
  dom.videoInput.addEventListener("change", (e) => loadVideoFile(e.target.files[0]));
  dom.btnRunVideo.addEventListener("click", runVideoDetect);

  dom.btnStartCam.addEventListener("click", startCamera);
  dom.btnStopCam.addEventListener("click", stopCamera);

  dom.emptyState.addEventListener("click", () => {
    if (state.mode === "image") dom.imageInput.click();
    else if (state.mode === "video") dom.videoInput.click();
    else if (state.mode === "camera") startCamera();
  });

  dom.confSlider.addEventListener("input", () => {
    state.conf = parseFloat(dom.confSlider.value);
    dom.confValue.textContent = state.conf.toFixed(2);
  });
  dom.confSlider.addEventListener("change", () => {
    if (state.demoMode) runDemoFrame();
    else if (state.mode === "image" && state.selectedImageFile) runImageDetect();
  });

  dom.verifyToggle.addEventListener("change", () => {
    state.verify = dom.verifyToggle.checked;
    if (state.demoMode) runDemoFrame();
    else if (state.mode === "image" && state.selectedImageFile) runImageDetect();
  });

  dom.audioToggle.addEventListener("change", () => {
    state.audio = dom.audioToggle.checked;
    if (state.audio) playAlertTone("P1");
  });

  // Drag & drop
  ["dragenter", "dragover"].forEach((ev) => {
    dom.viewportStage.addEventListener(ev, (e) => {
      e.preventDefault();
      dom.viewportStage.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dom.viewportStage.addEventListener(ev, (e) => {
      e.preventDefault();
      dom.viewportStage.classList.remove("dragover");
    });
  });
  dom.viewportStage.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    if (file.type.startsWith("video/")) loadVideoFile(file);
    else loadImageFile(file);
  });

  // Ctrl+V clipboard screenshot paste
  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          loadImageFile(file);
          showToast("已从剪贴板导入截图并开始推理");
          break;
        }
      }
    }
  });

  // Copy JSON / Export / Clear Alerts
  dom.btnCopyJson.addEventListener("click", async () => {
    if (!state.lastResponse) return showToast("暂无可复制的 JSON 报文", true);
    try {
      await navigator.clipboard.writeText(JSON.stringify(state.lastResponse, null, 2));
      showToast("已复制 Flask JSON 报文");
    } catch (_) {
      showToast("复制失败，请手动选中复制", true);
    }
  });

  dom.btnExportAlerts.addEventListener("click", () => {
    if (!state.alerts.length) return showToast("暂无告警记录可导出", true);
    const blob = new Blob([JSON.stringify(state.alerts, null, 2)], { type: "application/json;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `ridesense_alerts_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    a.click();
    showToast("已导出告警记录 JSON");
  });

  dom.btnClearAlerts.addEventListener("click", () => {
    state.alerts = [];
    state.sceneAlertCounts = { elevator: 0, night: 0, fire: 0, riding: 0 };
    renderAlerts();
    renderNodeList();
    showToast("已清空告警流水");
  });

  // ==================== Boot ====================
  const healthLink = $("healthLink");
  if (healthLink) healthLink.href = `${API_BASE}/api/health`;
  renderNodeList();
  updateViewportHeader();
  fetchHealth();
  setInterval(fetchHealth, 10000);
})();
