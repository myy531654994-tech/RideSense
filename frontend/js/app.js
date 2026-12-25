(() => {
  "use strict";

  // 支持同源托管 (:5000) 与独立静态运行 (:8080 / file:// / ?api=http://host:5000)
  const API_BASE = (() => {
    const q = new URLSearchParams(window.location.search).get("api");
    if (q) return q.replace(/\/+$/, "");
    if (!window.location.protocol.startsWith("http")) return "http://127.0.0.1:5000";
    if (window.location.port === "8080") {
      return `${window.location.protocol}//${window.location.hostname}:5000`;
    }
    return "";
  })();

  const SCENES = {
    elevator: {
      name: "电梯入梯",
      modelFallback: "weights/scene_a_best.pt",
      imgsz: 640,
      verifyHint: "开启后调用 count_riders 判定双载"
    },
    night: {
      name: "夜间低照度",
      modelFallback: "weights/scene_night_best.pt",
      imgsz: 640,
      verifyHint: "自动启用暗光 CLAHE+Gamma 对比度增强；开启复核后调用 count_riders 判定双载"
    },
    fire: {
      name: "消防明火",
      modelFallback: "weights/scene_b_best.pt",
      imgsz: 640,
      verifyHint: "开启后调用 verify_roi 过滤误报"
    },
    riding: {
      name: "骑行头盔",
      modelFallback: "weights/scene_c_best.pt",
      imgsz: 960,
      verifyHint: "开启后检测两轮车并向上外扩 0.85×车高，仅保留骑行区内的未戴头盔告警（过滤步行路人）"
    }
  };

  const BOX_COLORS = {
    P0: "#dc2626",
    P1: "#d97706",
    P2: "#ca8a04",
    INFO: "#16a34a"
  };

  const RISK_LABELS = {
    P0: "P0 紧急",
    P1: "P1 高危",
    P2: "P2 违规",
    INFO: "正常"
  };

  const CLASS_CN = {
    ebike: "电动自行车",
    bicycle: "普通自行车",
    fire: "明火",
    smoke: "烟雾",
    helmet: "戴头盔",
    no_helmet: "未戴头盔"
  };

  const state = {
    scene: "elevator",
    mode: "image",       // image | video | camera
    overlay: "hud",      // hud | backend
    conf: 0.35,
    verify: false,
    sampleMode: false,
    health: null,
    selectedImageFile: null,
    selectedImageUrl: null,
    selectedVideoFile: null,
    selectedVideoUrl: null,
    lastResponse: null,
    lastAnnotatedUrl: null,
    lastEnhancedUrl: null,
    alerts: [],
    alertFilter: "ALL",
    camStream: null,
    camActive: false,
    camBusy: false,
    httpsPort: null
  };

  const $ = (id) => document.getElementById(id);
  const dom = {
    connStatus: $("connStatus"),
    connText: $("connText"),
    btnSample: $("btnSample"),
    imageInput: $("imageInput"),
    videoInput: $("videoInput"),
    cameraCaptureInput: $("cameraCaptureInput"),
    btnChooseImage: $("btnChooseImage"),
    btnRunImage: $("btnRunImage"),
    btnChooseVideo: $("btnChooseVideo"),
    btnRunVideo: $("btnRunVideo"),
    btnStartCam: $("btnStartCam"),
    btnStopCam: $("btnStopCam"),
    btnSnapPhoto: $("btnSnapPhoto"),
    btnSwitchHttps: $("btnSwitchHttps"),
    btnEmptyUpload: $("btnEmptyUpload"),
    actionsImage: $("actionsImage"),
    actionsVideo: $("actionsVideo"),
    actionsCamera: $("actionsCamera"),
    confSlider: $("confSlider"),
    confValue: $("confValue"),
    verifyToggle: $("verifyToggle"),
    verifyHint: $("verifyHint"),
    osdMain: $("osdMain"),
    osdMeta: $("osdMeta"),
    sampleTag: $("sampleTag"),
    monitorStage: $("monitorStage"),
    previewImg: $("previewImg"),
    backendImg: $("backendImg"),
    camVideo: $("camVideo"),
    resultVideo: $("resultVideo"),
    hudCanvas: $("hudCanvas"),
    emptyView: $("emptyView"),
    busyMask: $("busyMask"),
    busyText: $("busyText"),
    metricLatency: $("metricLatency"),
    metricFps: $("metricFps"),
    metricObjects: $("metricObjects"),
    metricRisk: $("metricRisk"),
    metricAlertCount: $("metricAlertCount"),
    tabResultCount: $("tabResultCount"),
    tabAlertCount: $("tabAlertCount"),
    activeBanner: $("activeBanner"),
    detList: $("detList"),
    nodeSummary: $("nodeSummary"),
    modelTableBody: $("modelTableBody"),
    cntP0: $("cntP0"),
    cntP1: $("cntP1"),
    cntP2: $("cntP2"),
    alertList: $("alertList"),
    btnExportAlerts: $("btnExportAlerts"),
    btnClearAlerts: $("btnClearAlerts"),
    rawReqLine: $("rawReqLine"),
    btnCopyJson: $("btnCopyJson"),
    jsonView: $("jsonView"),
    healthLink: $("healthLink"),
    toast: $("toast")
  };

  function toast(msg, isErr = false) {
    dom.toast.textContent = msg;
    dom.toast.className = "toast show" + (isErr ? " err" : "");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { dom.toast.className = "toast"; }, 2400);
  }

  function esc(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function nowTime() {
    return new Date().toLocaleTimeString("zh-CN", { hour12: false });
  }

  function highlightJson(obj) {
    const raw = esc(JSON.stringify(obj, null, 2));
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

  function setBusy(show, text = "正在推理...") {
    dom.busyText.textContent = text;
    dom.busyMask.hidden = !show;
  }

  // ==================== Health & Model Table ====================
  async function checkHealth() {
    try {
      const res = await fetch(`${API_BASE}/api/health`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.health = data;
      state.httpsPort = data.https_port || null;
      const modeLabel = data.mock_mode ? "Mock 联调（无模型）" : "真实权重";
      const verifyLabel = data.verify_enabled ? " · 复核就绪" : "";
      dom.connStatus.className = "conn-status online";
      dom.connText.textContent = `Flask 已连接 · ${modeLabel}${verifyLabel}`;
      dom.nodeSummary.textContent = `${Object.keys(data.scenes || {}).length}/4`;
    } catch (_) {
      state.health = null;
      state.httpsPort = null;
      dom.connStatus.className = "conn-status offline";
      dom.connText.textContent = "后端未连接";
      dom.nodeSummary.textContent = "0/4";
    }
    updateCameraHttpsButton();
    renderModelTable();
    updateOsd();
  }

  function getHttpsUrl() {
    if (!state.httpsPort) return "";
    return `https://${window.location.hostname}:${state.httpsPort}${window.location.pathname}${window.location.search}`;
  }

  function updateCameraHttpsButton() {
    const needHttps = !window.isSecureContext && window.location.protocol === "http:" && Boolean(state.httpsPort);
    dom.btnSwitchHttps.hidden = !needHttps;
  }

  function renderModelTable() {
    const scenesMeta = state.health?.scenes || {};
    dom.modelTableBody.innerHTML = Object.entries(SCENES).map(([key, info]) => {
      const m = scenesMeta[key];
      const modelFile = m?.model_file || info.modelFallback;
      const shortName = modelFile.split("/").pop();
      const backend = m ? (m.backend === "pytorch_mock" ? "mock" : m.backend) : "--";
      const imgsz = m?.imgsz || info.imgsz;
      return `
        <tr class="${state.scene === key ? "active" : ""}" data-scene="${key}">
          <td>${esc(info.name)}</td>
          <td class="file-cell mono" title="${esc(modelFile)}">${esc(shortName)}</td>
          <td class="mono">${esc(backend)}</td>
          <td class="mono">${imgsz}</td>
        </tr>
      `;
    }).join("");

    dom.modelTableBody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => selectScene(tr.dataset.scene));
    });
  }

  function updateOsd() {
    const info = SCENES[state.scene];
    const m = state.health?.scenes?.[state.scene];
    const modelFile = state.sampleMode ? "内置样例" : (m?.model_file || info.modelFallback);
    const imgsz = m?.imgsz || info.imgsz;
    const natW = dom.previewImg.naturalWidth;
    const natH = dom.previewImg.naturalHeight;
    const sizeText = natW && natH && !dom.previewImg.hidden ? ` · ${natW}×${natH}` : "";

    const enhancedActive =
      state.scene === "night" ||
      (state.scene === "riding" && Boolean(state.lastResponse?.night_enhanced));
    const enhText = enhancedActive ? " · 低照度对比度增强" : "";
    dom.osdMain.textContent = `${info.name} · ${modelFile}`;
    dom.osdMeta.textContent = `imgsz=${imgsz}${enhText}${sizeText}`;
    dom.sampleTag.hidden = !state.sampleMode;
    dom.verifyHint.textContent = info.verifyHint;
  }

  function selectScene(scene) {
    if (!SCENES[scene]) return;
    state.scene = scene;
    document.querySelectorAll(".scene-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.scene === scene);
    });
    if (scene !== "night" && scene !== "riding") {
      state.lastEnhancedUrl = null;
    }
    renderModelTable();
    updateOsd();
    if (state.sampleMode) {
      loadSampleFrame();
    } else if (state.mode === "image" && state.selectedImageFile) {
      updateMediaVisibility();
      runImageDetect();
    }
  }

  // ==================== Mode & Media ====================
  function setMode(mode) {
    if (state.mode === "camera" && mode !== "camera") stopCamera();
    state.mode = mode;
    document.querySelectorAll('[data-mode]').forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    dom.actionsImage.hidden = mode !== "image";
    dom.actionsVideo.hidden = mode !== "video";
    dom.actionsCamera.hidden = mode !== "camera";
    updateCameraHttpsButton();
    updateMediaVisibility();
  }

  function updateMediaVisibility() {
    dom.previewImg.hidden = true;
    dom.backendImg.hidden = true;
    dom.camVideo.hidden = true;
    dom.resultVideo.hidden = true;
    dom.emptyView.hidden = true;

    if (state.mode === "camera") {
      if (state.camActive) {
        dom.camVideo.hidden = false;
      } else {
        dom.emptyView.hidden = false;
        clearCanvas();
      }
      return;
    }

    if (state.mode === "video") {
      if (dom.resultVideo.src) {
        dom.resultVideo.hidden = false;
      } else {
        dom.emptyView.hidden = false;
      }
      clearCanvas();
      return;
    }

    if (!dom.previewImg.src) {
      dom.emptyView.hidden = false;
      clearCanvas();
      return;
    }

    if (state.overlay === "backend" && state.lastAnnotatedUrl && !state.sampleMode) {
      dom.backendImg.src = state.lastAnnotatedUrl;
      dom.backendImg.hidden = false;
      clearCanvas();
    } else {
      dom.previewImg.hidden = false;
      if (!state.sampleMode && state.selectedImageUrl) {
        const targetSrc =
          (state.scene === "night" || state.scene === "riding") && state.lastEnhancedUrl
            ? state.lastEnhancedUrl
            : state.selectedImageUrl;
        if (dom.previewImg.getAttribute("src") !== targetSrc) {
          dom.previewImg.onload = () => {
            dom.previewImg.onload = null;
            drawBoxes(state.lastResponse?.detections || []);
          };
          dom.previewImg.src = targetSrc;
          return;
        }
      }
      drawBoxes(state.lastResponse?.detections || []);
    }
  }

  // ==================== Crisp Solid Bounding Boxes ====================
  function clearCanvas() {
    const rect = dom.monitorStage.getBoundingClientRect();
    dom.hudCanvas.width = Math.max(1, Math.round(rect.width));
    dom.hudCanvas.height = Math.max(1, Math.round(rect.height));
    dom.hudCanvas.getContext("2d").clearRect(0, 0, dom.hudCanvas.width, dom.hudCanvas.height);
  }

  function getMediaRect() {
    const stageRect = dom.hudCanvas.getBoundingClientRect();
    let el = null;
    let natW = 0;
    let natH = 0;

    if (state.mode === "camera" && state.camActive && dom.camVideo.videoWidth) {
      el = dom.camVideo;
      natW = dom.camVideo.videoWidth;
      natH = dom.camVideo.videoHeight;
    } else if (!dom.previewImg.hidden && dom.previewImg.naturalWidth) {
      el = dom.previewImg;
      natW = dom.previewImg.naturalWidth;
      natH = dom.previewImg.naturalHeight;
    }
    if (!el || !natW || !natH) return null;

    const r = el.getBoundingClientRect();
    const elRatio = r.width / r.height;
    const natRatio = natW / natH;
    let drawW = r.width;
    let drawH = r.height;
    let offX = r.left - stageRect.left;
    let offY = r.top - stageRect.top;

    if (natRatio > elRatio) {
      drawH = r.width / natRatio;
      offY += (r.height - drawH) / 2;
    } else {
      drawW = r.height * natRatio;
      offX += (r.width - drawW) / 2;
    }
    return { x: offX, y: offY, w: drawW, h: drawH, natW, natH };
  }

  function drawBoxes(detections) {
    const dpr = window.devicePixelRatio || 1;
    const rect = dom.hudCanvas.getBoundingClientRect();
    dom.hudCanvas.width = Math.max(1, Math.round(rect.width * dpr));
    dom.hudCanvas.height = Math.max(1, Math.round(rect.height * dpr));
    const ctx = dom.hudCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!detections || !detections.length) return;
    if (state.mode === "image" && state.overlay !== "hud" && !state.sampleMode) return;

    const mr = getMediaRect();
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
      const color = BOX_COLORS[d.level] || "#2563eb";

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);

      const cn = CLASS_CN[d.class_name] || d.class_name;
      let label = `${cn} ${Math.round((d.confidence || 0) * 100)}%`;
      if (d.on_vehicle === true) label += " · 骑行区确认";
      else if (d.verified === true) label += " · 已复核";
      if (typeof d.riders_count === "number" && d.riders_count >= 2) label += ` · ${d.riders_count}人`;

      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif';
      const tw = ctx.measureText(label).width;
      const pillW = tw + 10;
      const pillH = 20;
      const px = Math.max(mr.x, Math.min(x, mr.x + mr.w - pillW));
      const py = y - pillH >= mr.y ? y - pillH : y;

      ctx.fillStyle = color;
      ctx.fillRect(px, py, pillW, pillH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, px + 5, py + 14);
    });
  }

  window.addEventListener("resize", () => {
    if ((state.mode === "image" && !dom.previewImg.hidden) || (state.mode === "camera" && state.camActive)) {
      drawBoxes(state.lastResponse?.detections || []);
    }
  });

  // ==================== Render Results ====================
  function renderResult(resp, isSample = false, endpoint = "POST /api/detect") {
    state.lastResponse = resp;
    const ms = Number(resp.inference_ms ?? resp.avg_inference_ms ?? 0);
    const fps = Number(resp.fps_estimate ?? resp.avg_fps ?? (ms > 0 ? 1000 / ms : 0));
    const detections = resp.detections || [];
    const alerts = resp.alerts || [];

    dom.metricLatency.textContent = ms ? ms.toFixed(1) : "--";
    dom.metricFps.textContent = fps ? fps.toFixed(1) : "--";
    dom.metricObjects.textContent = String(detections.length);
    const alertTotal = typeof resp.alerts_count === "number" ? resp.alerts_count : alerts.length;
    dom.metricAlertCount.textContent = `${alertTotal} 条告警`;

    const rank = { P0: 3, P1: 2, P2: 1, INFO: 0 };
    let topLevel = "INFO";
    [...detections, ...alerts].forEach((item) => {
      if ((rank[item.level] || 0) > (rank[topLevel] || 0)) topLevel = item.level;
    });
    dom.metricRisk.textContent = RISK_LABELS[topLevel] || "正常";
    dom.metricRisk.className = "risk-pill risk-" + (topLevel === "INFO" ? "safe" : topLevel);

    if (resp.annotated_image_base64) {
      state.lastAnnotatedUrl = resp.annotated_image_base64;
    }
    if (resp.enhanced_image_base64) {
      state.lastEnhancedUrl = resp.enhanced_image_base64;
    } else if (resp.scene !== "night" && resp.scene !== "riding") {
      state.lastEnhancedUrl = null;
    } else if (!resp.night_enhanced) {
      state.lastEnhancedUrl = null;
    }

    // Banner
    if (alerts.length) {
      const topAlert = alerts.reduce((a, b) => ((rank[b.level] || 0) > (rank[a.level] || 0) ? b : a), alerts[0]);
      dom.activeBanner.hidden = false;
      dom.activeBanner.className = `alert-banner ${topAlert.level}`;
      dom.activeBanner.textContent = `${topAlert.level} · ${topAlert.description}`;
    } else {
      dom.activeBanner.hidden = true;
    }

    // Target list
    dom.tabResultCount.textContent = String(detections.length);
    if (!detections.length) {
      dom.detList.innerHTML = `<div class="pane-empty">${state.mode === "video" ? "视频已完成分析，请查看播放画面与告警记录" : "当前画面未检出目标"}</div>`;
    } else {
      dom.detList.innerHTML = detections.map((d) => {
        const cn = CLASS_CN[d.class_name] || d.class_name;
        const pct = Math.round((d.confidence || 0) * 100);
        const extras = [];
        if (d.on_vehicle === true) extras.push("两轮车骑行区关联通过");
        else if (d.verified === true) extras.push(`二级复核通过 (${d.verify_score ?? "--"})`);
        if (typeof d.riders_count === "number") extras.push(`姿态计数：${d.riders_count} 人`);
        return `
          <div class="det-row">
            <div class="det-row-top">
              <span class="det-name">${esc(cn)} <span class="det-en mono">${esc(d.class_name)}</span></span>
              <span class="lvl-badge ${esc(d.level)}">${esc(d.level)}</span>
            </div>
            <div class="det-row-meta mono">
              <span>置信度 ${pct}%</span>
              <span>[${(d.bbox_xyxy || []).join(", ")}]</span>
            </div>
            ${extras.length ? `<div class="det-extra">${esc(extras.join(" · "))}</div>` : ""}
          </div>
        `;
      }).join("");
    }

    // Raw JSON
    const printable = { ...resp };
    if (printable.annotated_image_base64) {
      printable.annotated_image_base64 = `[base64 image, ${printable.annotated_image_base64.length} chars]`;
    }
    if (printable.enhanced_image_base64) {
      printable.enhanced_image_base64 = `[base64 enhanced image, ${printable.enhanced_image_base64.length} chars]`;
    }
    dom.rawReqLine.textContent = `${isSample ? "[样例] " : ""}${endpoint} · ${resp.code} · ${nowTime()}`;
    dom.jsonView.innerHTML = highlightJson(printable);

    // Push alerts
    if (alerts.length) {
      alerts.forEach((a) => {
        if (!["P0", "P1", "P2"].includes(a.level)) return;
        state.alerts.unshift({
          time: nowTime(),
          scene: resp.scene || state.scene,
          level: a.level,
          type: a.type,
          confidence: a.confidence,
          description: a.description,
          sample: isSample
        });
      });
      if (state.alerts.length > 100) state.alerts = state.alerts.slice(0, 100);
      renderAlerts();
    }

    if (state.mode === "camera" && state.camActive) {
      drawBoxes(detections);
    } else if (state.mode === "image") {
      updateMediaVisibility();
    }
    updateOsd();
  }

  function renderAlerts() {
    let p0 = 0, p1 = 0, p2 = 0;
    state.alerts.forEach((a) => {
      if (a.level === "P0") p0++;
      else if (a.level === "P1") p1++;
      else if (a.level === "P2") p2++;
    });
    dom.cntP0.textContent = String(p0);
    dom.cntP1.textContent = String(p1);
    dom.cntP2.textContent = String(p2);
    dom.tabAlertCount.textContent = String(state.alerts.length);

    const list = state.alertFilter === "ALL"
      ? state.alerts
      : state.alerts.filter((a) => a.level === state.alertFilter);

    if (!list.length) {
      dom.alertList.innerHTML = `<div class="pane-empty">暂无告警记录</div>`;
      return;
    }

    dom.alertList.innerHTML = list.map((a) => {
      const sName = SCENES[a.scene]?.name || a.scene;
      return `
        <div class="alert-card ${esc(a.level)}">
          <div class="alert-card-top">
            <span class="lvl-badge ${esc(a.level)}">${esc(a.level)}</span>
            <span class="alert-card-scene">${esc(sName)}${a.sample ? " · 样例" : ""}</span>
          </div>
          <div class="alert-card-desc">${esc(a.description)}</div>
          <div class="alert-card-meta mono">
            <span>${esc(a.time)}</span>
            <span>conf=${Number(a.confidence || 0).toFixed(3)}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  // ==================== Image / Video / Camera ====================
  function loadImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      toast("请选择有效的图片文件", true);
      return;
    }
    setSampleMode(false);
    setMode("image");
    state.selectedImageFile = file;
    state.lastAnnotatedUrl = null;
    state.lastEnhancedUrl = null;
    dom.btnRunImage.disabled = false;

    if (state.selectedImageUrl) {
      URL.revokeObjectURL(state.selectedImageUrl);
      state.selectedImageUrl = null;
    }
    const url = URL.createObjectURL(file);
    state.selectedImageUrl = url;
    dom.previewImg.onload = () => {
      dom.previewImg.onload = null;
      updateMediaVisibility();
      updateOsd();
      runImageDetect();
    };
    dom.previewImg.src = url;
  }

  async function runImageDetect() {
    if (state.sampleMode) {
      loadSampleFrame();
      return;
    }
    if (!state.selectedImageFile) return;
    setBusy(true, "正在检测图片...");
    try {
      const fd = new FormData();
      fd.append("file", state.selectedImageFile);
      fd.append("scene", state.scene);
      fd.append("conf", state.conf.toFixed(2));
      fd.append("verify", String(state.verify));
      fd.append("return_image", state.overlay === "backend" ? "true" : "false");
      fd.append("return_enhanced", (state.scene === "night" || state.scene === "riding") ? "true" : "false");
      state.lastEnhancedUrl = null;

      const res = await fetch(`${API_BASE}/api/detect`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || data.code !== 200) throw new Error(data.message || `HTTP ${res.status}`);
      renderResult(data, false, `POST /api/detect?scene=${state.scene}`);
    } catch (err) {
      toast(`检测失败：${err.message}`, true);
    } finally {
      setBusy(false);
    }
  }

  function loadVideoFile(file) {
    if (!file || !file.type.startsWith("video/")) {
      toast("请选择有效的视频文件 (MP4/WebM)", true);
      return;
    }
    setSampleMode(false);
    setMode("video");
    state.selectedVideoFile = file;
    dom.btnRunVideo.disabled = false;
    if (state.selectedVideoUrl) {
      URL.revokeObjectURL(state.selectedVideoUrl);
      state.selectedVideoUrl = null;
    }
    const vurl = URL.createObjectURL(file);
    state.selectedVideoUrl = vurl;
    dom.resultVideo.src = vurl;
    updateMediaVisibility();
    toast(`已加载视频：${file.name}`);
  }

  async function runVideoDetect() {
    if (!state.selectedVideoFile) return;
    setBusy(true, "正在逐帧分析视频，请稍候...");
    try {
      const fd = new FormData();
      fd.append("file", state.selectedVideoFile);
      fd.append("scene", state.scene);
      fd.append("conf", state.conf.toFixed(2));
      fd.append("verify", String(state.verify));

      const res = await fetch(`${API_BASE}/api/detect/video`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || data.code !== 200) throw new Error(data.message || `HTTP ${res.status}`);
      if (data.output_video_url) {
        const vidUrl = data.output_video_url.startsWith("http")
          ? data.output_video_url
          : `${API_BASE}${data.output_video_url}`;
        dom.resultVideo.src = vidUrl;
        dom.resultVideo.load();
      }
      renderResult({ ...data, detections: [] }, false, `POST /api/detect/video?scene=${state.scene}`);
      updateMediaVisibility();
      const modeNote = data.mock_mode ? "（Mock 直通，无模型推理）" : "";
      toast(`分析完成${modeNote}：共 ${data.total_frames} 帧，处理 ${data.avg_fps} FPS`);
    } catch (err) {
      toast(`视频分析失败：${err.message}`, true);
    } finally {
      setBusy(false);
    }
  }

  async function startCamera() {
    setSampleMode(false);
    if (!navigator.mediaDevices?.getUserMedia) {
      if (state.httpsPort && window.location.protocol === "http:") {
        updateCameraHttpsButton();
        toast("局域网调用摄像头需 HTTPS：请点击上方「切换 HTTPS 开镜头」（首次打开点「高级 → 继续前往」），或改用「拍照检测」", true);
      } else {
        toast("当前环境不支持实时镜头（需 localhost 或 HTTPS），可点击「拍照检测」上传照片", true);
      }
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      state.camStream = stream;
      dom.camVideo.srcObject = stream;
      await dom.camVideo.play();
      state.camActive = true;
      dom.btnStartCam.disabled = true;
      dom.btnStopCam.disabled = false;
      updateMediaVisibility();
      cameraLoop();
    } catch (err) {
      toast(`无法开启摄像头：${err.message}`, true);
    }
  }

  function stopCamera() {
    state.camActive = false;
    state.camBusy = false;
    if (state.camStream) {
      state.camStream.getTracks().forEach((t) => t.stop());
      state.camStream = null;
    }
    dom.camVideo.srcObject = null;
    dom.btnStartCam.disabled = false;
    dom.btnStopCam.disabled = true;
    updateMediaVisibility();
  }

  const offCanvas = document.createElement("canvas");
  async function cameraLoop() {
    if (!state.camActive) return;
    if (!state.camBusy && dom.camVideo.videoWidth > 0) {
      state.camBusy = true;
      try {
        offCanvas.width = dom.camVideo.videoWidth;
        offCanvas.height = dom.camVideo.videoHeight;
        offCanvas.getContext("2d").drawImage(dom.camVideo, 0, 0);
        const blob = await new Promise((res) => offCanvas.toBlob(res, "image/jpeg", 0.78));
        if (blob && state.camActive) {
          const fd = new FormData();
          fd.append("file", blob, "frame.jpg");
          fd.append("scene", state.scene);
          fd.append("conf", state.conf.toFixed(2));
          fd.append("verify", String(state.verify));
          fd.append("return_image", "false");
          const res = await fetch(`${API_BASE}/api/detect`, { method: "POST", body: fd });
          if (res.ok) {
            const data = await res.json();
            if (data.code === 200) renderResult(data, false, `POST /api/detect?scene=${state.scene}`);
          }
        }
      } catch (_) {
        // skip transient frame error
      } finally {
        state.camBusy = false;
      }
    }
    setTimeout(cameraLoop, 180);
  }

  // ==================== Offline Sample Preview (On-Demand) ====================
  function makeSampleImage(scene) {
    const c = document.createElement("canvas");
    c.width = 1280;
    c.height = 720;
    const ctx = c.getContext("2d");

    const bg = {
      elevator: "#232a35",
      night: "#11151d",
      fire: "#241d20",
      riding: "#222933"
    }[scene] || "#1e242e";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 1280, 720);

    // Minimal geometric room/scene sketch
    ctx.fillStyle = "rgba(255,255,255,0.05)";
    if (scene === "elevator" || scene === "night") {
      ctx.fillRect(220, 70, 840, 580);
      ctx.fillStyle = scene === "night" ? "rgba(203,213,225,0.16)" : "rgba(226,232,240,0.22)";
      ctx.fillRect(360, 310, 290, 250);
      if (scene === "elevator") {
        ctx.strokeStyle = "rgba(226,232,240,0.28)";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.arc(825, 515, 48, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(975, 515, 48, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(825, 515);
        ctx.lineTo(900, 420);
        ctx.lineTo(975, 515);
        ctx.stroke();
      }
    } else if (scene === "fire") {
      ctx.fillStyle = "rgba(249,115,22,0.45)";
      ctx.beginPath();
      ctx.ellipse(570, 420, 95, 110, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(254,240,138,0.65)";
      ctx.beginPath();
      ctx.ellipse(570, 440, 42, 56, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(203,213,225,0.32)";
      ctx.beginPath();
      ctx.ellipse(785, 255, 120, 86, 0, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = "rgba(255,255,255,0.12)";
      ctx.fillRect(0, 520, 1280, 6);
      // 两轮车 1（左侧未戴头盔骑行者）
      ctx.fillStyle = "rgba(148,163,184,0.22)";
      ctx.fillRect(280, 390, 220, 130);
      // 两轮车 2（中间戴头盔骑行者）
      ctx.fillRect(620, 390, 220, 130);
      // 骑行者 1（未戴头盔）、骑行者 2（戴头盔）、路人（右侧无车未戴头盔）
      [[390, 260], [730, 260], [1060, 265]].forEach(([cx, cy]) => {
        ctx.fillStyle = "rgba(226,232,240,0.22)";
        ctx.beginPath();
        ctx.ellipse(cx, cy + 125, 42, 84, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(cx, cy, 30, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    ctx.fillStyle = "rgba(255,255,255,0.45)";
    ctx.font = "500 16px ui-monospace, Consolas, monospace";
    ctx.fillText(`SAMPLE · ${SCENES[scene].name} · 1280x720`, 28, 38);
    return c.toDataURL("image/png");
  }

  function buildSampleResponse(scene) {
    if (scene === "elevator") {
      const dets = [
        { class_id: 0, class_name: "ebike", confidence: 0.918, bbox_xyxy: [346, 296, 662, 576], level: "P1", ...(state.verify ? { riders_count: 2 } : {}) },
        { class_id: 1, class_name: "bicycle", confidence: 0.812, bbox_xyxy: [768, 380, 1030, 570], level: "INFO" }
      ];
      const alerts = [{ level: "P1", type: "ebike_detected", confidence: 0.918, description: "检测到电动自行车进入电梯/楼道区域（样例）" }];
      if (state.verify) alerts.push({ level: "P2", type: "double_riding", confidence: 0.918, description: "检测到电动自行车双载（2 人）（样例）" });
      return { code: 200, message: "success", mock_mode: true, scene, model_file: "weights/scene_a_best.pt", imgsz: 640, inference_ms: 8.6, fps_estimate: 116.3, detections: dets, alerts };
    }
    if (scene === "night") {
      return {
        code: 200, message: "success", mock_mode: true, scene, model_file: "weights/scene_night_best.pt", imgsz: 640, inference_ms: 9.1, fps_estimate: 109.9,
        detections: [{ class_id: 0, class_name: "ebike", confidence: 0.874, bbox_xyxy: [346, 296, 662, 576], level: "P1", ...(state.verify ? { riders_count: 1 } : {}) }],
        alerts: [{ level: "P1", type: "ebike_detected", confidence: 0.874, description: "检测到电动自行车（夜间专版 · 样例）" }]
      };
    }
    if (scene === "fire") {
      return {
        code: 200, message: "success", mock_mode: true, scene, model_file: "weights/scene_b_best.pt", imgsz: 640, inference_ms: 9.8, fps_estimate: 102.0,
        detections: [
          { class_id: 0, class_name: "fire", confidence: 0.896, bbox_xyxy: [468, 302, 672, 534], level: "P0", ...(state.verify ? { verified: true, verify_score: 0.962 } : {}) },
          { class_id: 1, class_name: "smoke", confidence: 0.784, bbox_xyxy: [660, 162, 912, 348], level: "P0", ...(state.verify ? { verified: true, verify_score: 0.915 } : {}) }
        ],
        alerts: [
          { level: "P0", type: "fire_detected", confidence: 0.896, description: `检测到明火核心区域${state.verify ? "（已复核）" : ""}（样例）` },
          { level: "P0", type: "smoke_detected", confidence: 0.784, description: `检测到疑似烟雾扩散${state.verify ? "（已复核）" : ""}（样例）` }
        ]
      };
    }
    const riderDet = {
      class_id: 1,
      class_name: "no_helmet",
      confidence: 0.864,
      bbox_xyxy: [352, 222, 428, 298],
      level: "P2",
      ...(state.verify ? { verified: true, on_vehicle: true, vehicle_bbox: [280, 390, 500, 520] } : {})
    };
    const helmetDet = { class_id: 0, class_name: "helmet", confidence: 0.912, bbox_xyxy: [692, 222, 768, 298], level: "INFO" };
    const pedDet = { class_id: 1, class_name: "no_helmet", confidence: 0.798, bbox_xyxy: [1022, 227, 1098, 303], level: "P2" };
    const dets = state.verify ? [riderDet, helmetDet] : [riderDet, helmetDet, pedDet];
    const alerts = [
      {
        level: "P2",
        type: "no_helmet_detected",
        confidence: 0.864,
        description: state.verify
          ? "检测到骑行者未佩戴安全头盔（已关联两轮车骑行区 · 样例）"
          : "检测到骑行者未佩戴头盔（样例）"
      }
    ];
    if (!state.verify) {
      alerts.push({
        level: "P2",
        type: "no_helmet_detected",
        confidence: 0.798,
        description: "检测到疑似未佩戴头盔（步行路人误报 · 开启二级复核可过滤）"
      });
    }
    return {
      code: 200, message: "success", mock_mode: true, scene, model_file: "weights/scene_c_best.pt", imgsz: 960, inference_ms: 14.2, fps_estimate: 70.4,
      detections: dets,
      alerts
    };
  }

  function loadSampleFrame() {
    if (state.mode !== "image") setMode("image");
    dom.previewImg.onload = () => {
      renderResult(buildSampleResponse(state.scene), true, `POST /api/detect?scene=${state.scene}`);
    };
    dom.previewImg.src = makeSampleImage(state.scene);
  }

  function setSampleMode(on) {
    state.sampleMode = on;
    dom.btnSample.classList.toggle("active", on);
    dom.btnSample.textContent = on ? "退出样例" : "离线样例";
    dom.sampleTag.hidden = !on;
    if (on) {
      stopCamera();
      loadSampleFrame();
    } else {
      updateOsd();
    }
  }

  // ==================== Event Bindings ====================
  document.querySelectorAll(".scene-tab").forEach((btn) => {
    btn.addEventListener("click", () => selectScene(btn.dataset.scene));
  });

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.querySelectorAll("[data-overlay]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-overlay]").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      state.overlay = btn.dataset.overlay;
      if (state.overlay === "backend" && !state.lastAnnotatedUrl && state.selectedImageFile && !state.sampleMode) {
        runImageDetect();
      } else {
        updateMediaVisibility();
      }
    });
  });

  document.querySelectorAll(".insp-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".insp-tab").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      $("paneResults").classList.toggle("active", tab === "results");
      $("paneAlerts").classList.toggle("active", tab === "alerts");
      $("paneRaw").classList.toggle("active", tab === "raw");
    });
  });

  document.querySelectorAll(".filter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-chip").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      state.alertFilter = btn.dataset.filter;
      renderAlerts();
    });
  });

  dom.btnSample.addEventListener("click", () => setSampleMode(!state.sampleMode));
  dom.btnChooseImage.addEventListener("click", () => dom.imageInput.click());
  dom.imageInput.addEventListener("change", (e) => loadImageFile(e.target.files[0]));
  dom.btnRunImage.addEventListener("click", runImageDetect);

  dom.btnChooseVideo.addEventListener("click", () => dom.videoInput.click());
  dom.videoInput.addEventListener("change", (e) => loadVideoFile(e.target.files[0]));
  dom.btnRunVideo.addEventListener("click", runVideoDetect);

  dom.btnStartCam.addEventListener("click", startCamera);
  dom.btnStopCam.addEventListener("click", stopCamera);
  dom.btnSnapPhoto.addEventListener("click", () => dom.cameraCaptureInput.click());
  dom.cameraCaptureInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) {
      loadImageFile(file);
      e.target.value = "";
    }
  });
  dom.btnSwitchHttps.addEventListener("click", () => {
    const url = getHttpsUrl();
    if (url) window.location.href = url;
  });

  dom.btnEmptyUpload.addEventListener("click", () => {
    if (state.mode === "video") dom.videoInput.click();
    else if (state.mode === "camera") startCamera();
    else dom.imageInput.click();
  });

  dom.confSlider.addEventListener("input", () => {
    state.conf = parseFloat(dom.confSlider.value);
    dom.confValue.textContent = state.conf.toFixed(2);
  });
  dom.confSlider.addEventListener("change", () => {
    if (state.sampleMode) loadSampleFrame();
    else if (state.mode === "image" && state.selectedImageFile) runImageDetect();
  });

  dom.verifyToggle.addEventListener("change", () => {
    state.verify = dom.verifyToggle.checked;
    if (state.sampleMode) loadSampleFrame();
    else if (state.mode === "image" && state.selectedImageFile) runImageDetect();
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dom.monitorStage.addEventListener(ev, (e) => {
      e.preventDefault();
      dom.monitorStage.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dom.monitorStage.addEventListener(ev, (e) => {
      e.preventDefault();
      dom.monitorStage.classList.remove("dragover");
    });
  });
  dom.monitorStage.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    if (file.type.startsWith("video/")) loadVideoFile(file);
    else loadImageFile(file);
  });

  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          loadImageFile(file);
          toast("已粘贴截图并开始检测");
          break;
        }
      }
    }
  });

  dom.btnCopyJson.addEventListener("click", async () => {
    if (!state.lastResponse) return toast("暂无可复制的报文", true);
    try {
      await navigator.clipboard.writeText(JSON.stringify(state.lastResponse, null, 2));
      toast("已复制 JSON 报文");
    } catch (_) {
      toast("复制失败", true);
    }
  });

  dom.btnExportAlerts.addEventListener("click", () => {
    if (!state.alerts.length) return toast("暂无告警可导出", true);
    const blob = new Blob([JSON.stringify(state.alerts, null, 2)], { type: "application/json;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `ridesense_alerts_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    a.click();
    toast("已导出告警记录");
  });

  dom.btnClearAlerts.addEventListener("click", () => {
    state.alerts = [];
    renderAlerts();
    toast("已清空告警记录");
  });

  // ==================== Boot ====================
  dom.healthLink.href = `${API_BASE}/api/health`;
  renderModelTable();
  updateOsd();
  checkHealth();
  setInterval(checkHealth, 10000);
})();
