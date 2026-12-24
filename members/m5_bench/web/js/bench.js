/* ============================================================
   RideSense · 成员5 前端控制台逻辑（零依赖，离线可用）
   数据全部来自成员5 后端 /api/*，不内置任何伪造指标。
   ============================================================ */
(() => {
  'use strict';

  // ---------- 常量 ----------
  const CORE_MODELS = [
    { model: 'yolov5su', tag: 'V5s', label: 'YOLOv5s', nms_free: '否', batch: 32, gen: 'v5' },
    { model: 'yolov10s', tag: 'V10s', label: 'YOLOv10s', nms_free: '是（端到端）', batch: 32, gen: 'v10' },
    { model: 'yolo12s', tag: 'V12s', label: 'YOLO12s', nms_free: '否（Attention）', batch: 16, gen: 'v12' },
    { model: 'yolo26n', tag: 'V26n', label: 'YOLO26n', nms_free: '可选', batch: 32, gen: 'v26n' },
    { model: 'yolo26s', tag: 'V26s', label: 'YOLO26s', nms_free: '可选', batch: 32, gen: 'v26s' },
  ];
  const PALETTE = ['#2f7d6d', '#c96a3f', '#4a6fa5', '#8a6bb1', '#b8912f', '#3f8f9b', '#a6587a'];
  const PANES = ['overview', 'table', 'pareto', 'export', 'overall', 'delivery'];
  const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)');

  // ---------- 状态 ----------
  const state = {
    tab: 'overview',
    health: null,
    benchmark: null,
    config: null,
    deliverables: null,
    weights: null,
    report: null,
    tasks: [],
    currentTask: null,
    pollTimer: null,
    export: { half: true, deliver: false },
    tableFilter: 'all',
    tableSort: 'default',
    expandedKey: null,
    paretoX: 'latency_onnx',
    paretoY: 'map50',
    paretoPoints: [],
    paretoFrontier: new Set(),
    selectedPareto: null,
    paretoLoading: false,
    deliveryFilter: 'all',
    reportDoc: 'report',
    overallHealth: null,
    overallBench: null,
    lastLoaded: null,
    pngTs: Date.now(),
  };

  // ---------- 小工具 ----------
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = (v) => {
    if (v === null || v === undefined || v === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const fmt = (v, d = 1) => { const n = num(v); return n === null ? '—' : n.toFixed(d); };
  const fmtInt = (v) => { const n = num(v); return n === null ? '—' : Math.round(n).toLocaleString('en-US'); };
  const SPLIT_CN = { train: '训练集', valid: '验证集', test: '测试集' };
  const modeCn = (m) => ({ full: '正式评测', smoke: '快速验证版' }[m] || m || '未知');
  const SCENE_CN = { elevator: '电梯入梯', night: '夜间低照度', fire: '消防明火', riding: '骑行头盔' };
  const baseName = (p) => String(p || '').replace(/\\/g, '/').split('/').filter(Boolean).pop() || String(p || '');
  const pick = (obj, keys) => { for (const k of keys) { if (obj && obj[k] !== undefined && obj[k] !== null && obj[k] !== '') return obj[k]; } return null; };
  const coreMeta = (model) => CORE_MODELS.find((m) => m.model === model) || null;
  const colorFor = (model) => { const i = CORE_MODELS.findIndex((m) => m.model === model); return PALETTE[(i >= 0 ? i : hashStr(String(model))) % PALETTE.length]; };
  function hashStr(s) { let h = 0; for (let i = 0; i < s.length; i += 1) h = (h * 31 + s.charCodeAt(i)) >>> 0; return h; }
  function shortTime(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false });
  }
  function speedupOf(r) {
    const s = num(r?.speedup);
    if (s !== null) return s;
    const a = num(r?.pytorch_fps), b = num(r?.onnx_fps);
    return a && b ? b / a : null;
  }
  const displayName = (r) => r?.display_name || r?.label || r?.model || '未知模型';
  const shortLabel = (r) => (coreMeta(r?.model)?.tag) || String(r?.model || r?.tag || '').slice(0, 7);

  async function api(path, options = {}) {
    const opts = { ...options, headers: { ...(options.body ? { 'Content-Type': 'application/json' } : {}), ...(options.headers || {}) } };
    let resp;
    try {
      resp = await fetch(path, opts);
    } catch (e) {
      const err = new Error('无法连接成员5 后端（' + location.origin + '）');
      err.network = true;
      throw err;
    }
    let data = null;
    const text = await resp.text();
    try { data = text ? JSON.parse(text) : null; } catch (e) { data = null; }
    if (!resp.ok) {
      const err = new Error((data && (data.message || data.error)) || `HTTP ${resp.status}`);
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  // ---------- Toast ----------
  function toast(msg, type = 'ok', ms = 3400) {
    const stack = $('#toastStack');
    if (!stack) return;
    const el = document.createElement('div');
    el.className = `toast ${type === 'ok' ? '' : type}`;
    const icon = type === 'error' ? '✕' : type === 'warn' ? '!' : '✓';
    el.innerHTML = `<span aria-hidden="true">${icon}</span><span>${esc(msg)}</span>`;
    stack.appendChild(el);
    setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, ms);
  }

  // ---------- 复制 ----------
  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; }
    } catch (e) { /* fallthrough */ }
    try {
      const ta = document.createElement('textarea');
      ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.left = '-9999px'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select(); ta.setSelectionRange(0, text.length);
      const ok = document.execCommand('copy'); ta.remove(); return ok;
    } catch (e) { return false; }
  }
  function flashCopiedBtn(btn, ok) {
    if (!btn) return;
    if (!btn.dataset.origText) btn.dataset.origText = btn.textContent;
    btn.textContent = ok ? '已复制 ✓' : '复制失败';
    btn.classList.toggle('copied', ok);
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => { btn.textContent = btn.dataset.origText; btn.classList.remove('copied'); }, 1300);
  }

  // ---------- 数字滚动 ----------
  function animateNumber(el, target, { decimals = 0, duration = 800 } = {}) {
    const t = num(target);
    if (t === null) { el.textContent = '—'; return; }
    if (REDUCED_MOTION.matches) { el.textContent = t.toFixed(decimals); return; }
    const t0 = performance.now();
    const from = 0;
    function frame(now) {
      const p = Math.min(1, (now - t0) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (from + (t - from) * eased).toFixed(decimals);
      if (p < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  // ---------- 主题 ----------
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('m5-theme', theme); } catch (e) { /* ignore */ }
  }
  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem('m5-theme'); } catch (e) { /* ignore */ }
    applyTheme(saved === 'dark' ? 'dark' : 'light');
  }
  function toggleTheme(ev) {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    const x = ev.clientX || window.innerWidth - 40;
    const y = ev.clientY || 24;
    if (typeof document.startViewTransition === 'function' && !REDUCED_MOTION.matches) {
      document.documentElement.style.setProperty('--tx', `${x}px`);
      document.documentElement.style.setProperty('--ty', `${y}px`);
      document.startViewTransition(() => applyTheme(next));
    } else {
      applyTheme(next);
    }
  }

  // ---------- 滚动 / 导航 ----------
  function moveIndicator(btn) {
    const ind = $('#navIndicator');
    if (!ind || !btn) return;
    ind.style.width = `${btn.offsetWidth}px`;
    ind.style.left = `${btn.offsetLeft}px`;
  }
  function observeReveals() {
    const items = $$('.reveal:not(.in)');
    if (!('IntersectionObserver' in window)) { items.forEach((el) => el.classList.add('in')); return; }
    if (!observeReveals._io) {
      observeReveals._io = new IntersectionObserver((entries) => {
        entries.forEach((en) => { if (en.isIntersecting) { en.target.classList.add('in'); observeReveals._io.unobserve(en.target); } });
      }, { threshold: 0.04, rootMargin: '0px 0px -20px 0px' });
    }
    items.forEach((el) => {
      const rect = el.getBoundingClientRect();
      // 隐藏 pane 内元素或视口外元素直接显示：保证整页截图/打印/低配环境不会出现空白区块
      if ((rect.width === 0 && rect.height === 0) || rect.top >= window.innerHeight * 0.98) el.classList.add('in');
      else observeReveals._io.observe(el);
    });
  }
  function switchTab(name, { scroll = true, updateHash = true } = {}) {
    if (!PANES.includes(name)) name = 'overview';
    state.tab = name;
    $$('.nav-tab').forEach((b) => {
      const on = b.dataset.tab === name;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    const btn = $(`.nav-tab[data-tab="${name}"]`);
    if (btn) moveIndicator(btn);
    $$('.pane').forEach((p) => p.classList.toggle('active', p.dataset.pane === name));
    if (updateHash) { try { history.replaceState(null, '', `#${name}`); } catch (e) { /* ignore */ } }
    observeReveals();
    if (name === 'table') { renderTable(); renderCharts(); }
    if (name === 'pareto') { renderPareto(); renderPng(); }
    if (name === 'export') { refreshWeights(); refreshTasks(); updateCmdPreview(); }
    if (name === 'overall') { renderOverallStatus(); renderOverallBench(); if (!state.overallHealth) probeOverall(true); }
    if (name === 'delivery') { refreshDeliverables(); refreshReport(); }
    if (scroll) {
      const topbar = $('#topbar');
      const pane = $(`.pane[data-pane="${name}"]`);
      if (pane) {
        const y = pane.getBoundingClientRect().top + window.scrollY - (topbar ? topbar.offsetHeight : 0) - 14;
        if (Math.abs(window.scrollY - y) > 140) window.scrollTo({ top: Math.max(0, y), behavior: REDUCED_MOTION.matches ? 'auto' : 'smooth' });
      }
    }
  }

  // ---------- 连接状态 ----------
  function setConn(ok) {
    const pill = $('#connPill'), text = $('#connText'), banner = $('#offlineBanner');
    pill.classList.toggle('ok', ok);
    pill.classList.toggle('bad', !ok);
    text.textContent = ok ? '服务在线' : '服务未连接';
    banner.hidden = ok;
    if (!ok) banner.textContent = '暂时连不上评测服务。请确认评测服务已启动，然后点击「刷新实时数据」。';
  }

  // ============================================================
  // 数据加载
  // ============================================================
  async function refreshCore() {
    const reqs = [
      ['health', '/api/health'], ['benchmark', '/api/benchmark'], ['config', '/api/config'],
      ['deliverables', '/api/deliverables'], ['weights', '/api/weights'], ['report', '/api/report'],
    ];
    const settled = await Promise.allSettled(reqs.map(([, url]) => api(url)));
    let offline = false;
    settled.forEach((res, i) => {
      const key = reqs[i][0];
      if (res.status === 'fulfilled') state[key] = res.value;
      else { if (key === 'health') offline = true; }
    });
    setConn(!offline);
    state.lastLoaded = new Date();
    renderAll();
    return !offline;
  }
  async function refreshWeights() { try { state.weights = await api('/api/weights'); renderWeights(); } catch (e) { /* offline handled globally */ } }
  async function refreshDeliverables() { try { state.deliverables = await api('/api/deliverables'); renderDeliveryAll(); } catch (e) { /* ignore */ } }
  async function refreshReport() { try { state.report = await api('/api/report'); renderReport(); } catch (e) { /* ignore */ } }
  async function refreshTasks() { try { const r = await api('/api/tasks'); state.tasks = r.items || []; renderTaskHistory(); } catch (e) { /* ignore */ } }

  function renderAll() {
    renderSummary();
    renderProtocol();
    renderOverviewTable();
    renderPipeline();
    renderTable();
    renderCharts();
    renderPareto();
    renderPng();
    renderRuntime();
    renderWeights();
    updateCmdPreview();
    renderDeliveryAll();
    renderReport();
    renderOverallStatus();
    renderOverallBench();
    renderIntegration();
    renderTaskHistory();
    const svc = $('#footerService');
    if (svc) svc.textContent = state.health ? '评测服务运行中' : '评测服务未连接';
  }

  // ============================================================
  // 指标卡 / 口径
  // ============================================================
  function renderSummary() {
    const s = state.benchmark?.summary;
    const cfg = state.config || {};
    const ds = cfg.dataset_stats || {};
    const cards = $$('.metric-card');
    cards.forEach((c) => c.classList.remove('loading'));

    const corePresent = s ? s.core_present : 0;
    animateNumber($('#mModels'), corePresent);
    $('#mModelsSub').textContent = s && s.total
      ? `已评测 ${s.evaluated} 个 · 共 ${s.total} 条记录`
      : '等待实测数据';

    const mapEl = $('#mMap');
    if (s && s.best_map_value !== null && s.best_map_value !== undefined) {
      animateNumber(mapEl, s.best_map_value, { decimals: 1 });
      $('#mMapSub').textContent = `冠军 ${displayName((state.benchmark.records || []).find((r) => r.model === s.best_map_model))}`;
      mapEl.closest('.metric-card').classList.add('good');
    } else { mapEl.textContent = '—'; $('#mMapSub').textContent = '精度冠军待揭晓'; }

    const fpsEl = $('#mFps');
    if (s && s.best_onnx_fps !== null && s.best_onnx_fps !== undefined) {
      animateNumber(fpsEl, s.best_onnx_fps, { decimals: 1 });
      $('#mFpsSub').textContent = `来自 ${displayName((state.benchmark.records || []).find((r) => r.model === s.best_onnx_fps_model))}`;
      fpsEl.closest('.metric-card').classList.add('good');
    } else { fpsEl.textContent = '—'; $('#mFpsSub').textContent = '加速后帧率待测'; }

    const targetEl = $('#mTarget');
    const targetCard = targetEl.closest('.metric-card');
    targetCard.classList.remove('good', 'warn', 'bad');
    const allRecs = state.benchmark?.records || [];
    const precs = [...new Set(allRecs.map((r) => String(r.precision || '').toLowerCase()).filter(Boolean))];
    const isFormalGpu = (s?.modes || []).includes('full') && precs.includes('fp16');
    if (s && s.meets_30fps) {
      targetCard.classList.add('good');
      if (isFormalGpu) {
        targetEl.textContent = '达标';
        $('#mTargetSub').textContent = `最高加速帧率 ${fmt(s.max_onnx_fps)} FPS ≥ 30`;
      } else {
        targetEl.textContent = '达标';
        $('#mTargetSub').textContent = `快速验证版 ${fmt(s.max_onnx_fps)} FPS · 半精度待复测`;
      }
    } else if (s && s.max_onnx_fps !== null && s.max_onnx_fps !== undefined) {
      targetEl.textContent = '未达标'; targetCard.classList.add('warn');
      $('#mTargetSub').textContent = `最高加速帧率 ${fmt(s.max_onnx_fps)} FPS，低于 30`;
    } else if (s && s.total) {
      targetEl.textContent = '待测'; targetCard.classList.add('warn');
      $('#mTargetSub').textContent = '已有横评成绩，加速测速待完成';
    } else {
      targetEl.textContent = '待测'; targetCard.classList.add('warn');
      $('#mTargetSub').textContent = '加速实测后判定';
    }

    const balEl = $('#mBalance');
    const balRec = s && s.best_balance_model ? (state.benchmark.records || []).find((r) => r.model === s.best_balance_model) : null;
    if (balRec) {
      balEl.textContent = displayName(balRec);
      $('#mBalanceSub').textContent = `mAP ${fmt(balRec.map50_pct)}% · 加速版 ${fmt(balRec.onnx_fps)} FPS`;
      balEl.closest('.metric-card').classList.add('good');
    } else { balEl.textContent = '—'; $('#mBalanceSub').textContent = '精度 × 速度综合评分'; }

    animateNumber($('#mDataset'), ds.total_images || 0);
    const sp = ds.splits || {};
    const splitTxt = ['train', 'valid', 'test'].map((k) => `${SPLIT_CN[k]} ${sp[k]?.images ?? 0}`).join(' / ');
    $('#mDatasetSub').textContent = (ds.total_images ? splitTxt : '尚未准备评测数据').slice(0, 48);

    // 评测类型徽章
    const badge = $('#modeBadge');
    badge.classList.remove('full', 'smoke');
    const modes = s?.modes || [];
    const hw = s?.hardware || [];
    if (modes.includes('full')) { badge.classList.add('full'); badge.textContent = `正式评测 · ${hw[0] || 'GPU'}`; }
    else if (modes.includes('smoke')) { badge.classList.add('smoke'); badge.textContent = '快速验证版'; }
    else if (modes.length) { badge.classList.add('smoke'); badge.textContent = '仅加速测速'; }
    else { badge.textContent = '待实测'; }
    badge.title = modes.length ? `评测类型：${modes.map(modeCn).join(' / ')}；硬件：${hw.join(' / ') || '未知'}` : '尚无实测数据';

    // 数据集 chip
    const chip = $('#heroDatasetChip');
    chip.textContent = `评测图片：${ds.total_images ? `${ds.total_images} 张` : '待准备'}`;

    // 数据说明条
    const alert = $('#dataAlert');
    if (!s) { alert.hidden = true; }
    else if (!s.total) {
      alert.hidden = false;
      alert.innerHTML = '<b>还没有实测记录：</b>数据文件目前为空，请先完成模型评测或加速测速，成绩会自动更新到这里。';
    } else if (modes.includes('smoke') && !modes.includes('full')) {
      alert.hidden = false;
      alert.innerHTML = '<b>当前展示的是「快速验证版」成绩：</b>用极少的训练轮数和缩小的图片尺寸快速跑通全部流程（硬件：' + esc(hw.join(' / ') || '未知') + '），用来确认每个环节都能真实跑起来。正式成绩需在显卡上按完整参数训练后自动替换。';
    } else if (!modes.includes('full') && !modes.includes('smoke') && modes.length) {
      alert.hidden = false;
      alert.innerHTML = '<b>目前只有加速测速成绩：</b>还缺少五个模型的横向评测成绩，补齐后会自动显示精度对比。';
    } else { alert.hidden = true; }
  }

  // ============================================================
  // 总览：协议 / 数据集 / 速览表 / 流水线
  // ============================================================
  function renderProtocol() {
    const cfg = state.config || {};
    const p = cfg.protocol || {};
    const grid = $('#protocolGrid');
    const items = [
      ['训练轮数', p.epochs ?? '—'],
      ['输入图片尺寸', p.imgsz ?? '—'],
      ['随机种子', p.seed ?? '—'],
      ['数据加载线程', p.workers ?? '—'],
      ['参评模型', '5 个'],
    ];
    grid.innerHTML = items.map(([k, v]) => `<div class="proto-cell"><div class="pk">${esc(k)}</div><div class="pv">${esc(v)}</div></div>`).join('');

    const ds = cfg.dataset_stats || {};
    const sp = ds.splits || {};
    const total = Math.max(1, Number(ds.total_images) || 0);
    $('#splitBars').innerHTML = ['train', 'valid', 'test'].map((k) => {
      const n = Number(sp[k]?.images) || 0;
      const pct = (n / total) * 100;
      return `<div class="split-item">
        <div class="sk"><span>${SPLIT_CN[k]}</span><b>${n} 张 · ${pct.toFixed(0)}%</b></div>
        <div class="split-track"><div class="split-fill" style="width:${n ? Math.max(4, pct) : 0}%"></div></div>
      </div>`;
    }).join('');
  }

  function renderOverviewTable() {
    const core = state.benchmark?.core || [];
    const tbody = $('#overviewTbody');
    if (!core.length) {
      tbody.innerHTML = CORE_MODELS.map((m) => `<tr><td><div class="model-cell"><span class="model-dot" style="background:${colorFor(m.model)}"></span><div><div class="model-name">${esc(m.label)}</div><div class="model-code">${esc(m.model)}</div></div></div></td><td class="num">—</td><td class="num">—</td><td>${esc(m.nms_free)}</td><td><span class="status-badge sb-pending">待评测</span></td></tr>`).join('');
    } else {
      tbody.innerHTML = core.map(({ meta, record }) => {
        const r = record;
        const evalState = r ? statusOfRecord(r) : { cls: 'sb-pending', text: '待评测' };
        return `<tr class="row-main" data-model="${esc(meta.model)}">
          <td><div class="model-cell"><span class="model-dot" style="background:${colorFor(meta.model)}"></span><div><div class="model-name">${esc(meta.label)}</div><div class="model-code">${esc(meta.model)}</div></div></div></td>
          <td class="num">${r && r.map50_pct !== null && r.map50_pct !== undefined ? `${fmt(r.map50_pct)}%` : '—'}</td>
          <td class="num">${r && r.onnx_fps !== null && r.onnx_fps !== undefined ? fmt(r.onnx_fps) : '—'}</td>
          <td>${esc(meta.nms_free)}</td>
          <td><span class="status-badge ${evalState.cls}">${evalState.text}</span></td>
        </tr>`;
      }).join('');
    }

    const s = state.benchmark?.summary;
    const hint = $('#overviewHint');
    if (!state.benchmark) {
      hint.innerHTML = '暂时读不到评测数据，请确认评测服务已启动后点击「刷新实时数据」。';
    } else if (!s || !s.total) {
      hint.innerHTML = '还没有实测记录，完成评测或加速测速后这里会自动更新。';
    } else {
      const onnxCount = (state.benchmark.records || []).filter((r) => r.onnx_fps !== null && r.onnx_fps !== undefined).length;
      hint.innerHTML = `已评测核心模型 <b>${s.evaluated}/${s.core_expected}</b>；完成加速测速 <b>${onnxCount}/${s.total}</b> 个；评测类型 <b>${esc((s.modes || []).map(modeCn).join(' / ') || '未知')}</b> · 硬件 <b>${esc((s.hardware || []).join(' / ') || '未知')}</b> · 输入尺寸 ${esc(s.imgsz ?? '—')} · 训练 ${esc(s.epochs ?? '—')} 轮。`;
    }
  }

  function statusOfRecord(r) {
    if (!r) return { cls: 'sb-pending', text: '待评测' };
    const isSmoke = r.mode === 'smoke';
    if (r.error) return { cls: 'sb-fail', text: '失败' };
    if (r.map50_pct !== null && r.map50_pct !== undefined) {
      return isSmoke ? { cls: 'sb-warn', text: '已评测 · 快速验证' } : { cls: 'sb-ok', text: '已评测' };
    }
    if (r.onnx_fps !== null && r.onnx_fps !== undefined) {
      return isSmoke ? { cls: 'sb-warn', text: '已测速 · 快速验证' } : { cls: 'sb-ok', text: '已测速' };
    }
    return { cls: 'sb-pending', text: '待评测' };
  }

  function pipelineSteps() {
    const b = state.benchmark;
    const s = b?.summary || {};
    const cfg = state.config || {};
    const ds = cfg.dataset_stats || {};
    const records = b?.records || [];
    const doneEval = (b?.core || []).filter((c) => c.evaluated).length;
    const hasWeight = (state.deliverables?.items || []).some((i) => i.key === 'weight_v26n_onnx' && i.exists);
    const onnxMeasured = records.some((r) => r.onnx_fps !== null && r.onnx_fps !== undefined);
    const hasPareto = !!s.pareto_exists;
    const hasOverallBench = !!(state.overallBench || (state.deliverables?.items || []).some((i) => i.path === 'results/m5/flask_api_bench.json' && i.exists));
    const reportExists = (state.deliverables?.items || []).some((i) => i.key === 'report_defense' && i.exists);
    return [
      { id: 'env', title: '运行环境就绪', desc: '检测显卡、训练框架与加速推理组件是否可用。', st: state.health ? 'done' : 'todo', stText: state.health ? '已完成' : '待执行' },
      { id: 'data', title: '准备评测数据集', desc: '从公开骑行数据集中取出同类目标，按训练 / 验证 / 测试切分，五个模型共用同一份数据。', st: (ds.total_images || 0) > 0 ? 'done' : 'todo', stText: (ds.total_images || 0) > 0 ? `已完成 · ${ds.total_images} 张` : '待执行' },
      { id: 'bench', title: '五个模型同条件横评', desc: '五代 YOLO 在相同训练轮数、相同图片尺寸下训练，并在同一份测试集上测精度。', st: doneEval >= 5 ? (s.modes?.includes('full') ? 'done' : 'partial') : (records.length ? 'partial' : 'todo'), stText: doneEval >= 5 ? (s.modes?.includes('full') ? '已完成 · 5/5' : '已跑通 · 快速验证版') : records.length ? `进行中 · ${doneEval}/5` : '待执行' },
      { id: 'onnx', title: 'ONNX 导出与同卡测速', desc: '把模型转成 ONNX 加速格式，在同一张显卡上对比转换前后的延迟与帧率。', st: hasWeight ? 'done' : (onnxMeasured ? 'partial' : 'todo'), stText: hasWeight ? '已完成 · 含交付模型' : onnxMeasured ? '部分完成 · 待生成交付模型' : '待执行' },
      { id: 'pareto', title: '帕累托对比图', desc: '根据真实成绩绘制「精度 × 速度」前沿图，找出不会被其他模型全面超越的最优候选。', st: hasPareto ? 'done' : 'todo', stText: hasPareto ? '已完成' : '待执行' },
      { id: 'deliver', title: '系统联动与交付归档', desc: '让整体系统用上 ONNX 加速模型，实测整机响应速度，并归档实验报告与答辩材料。', st: (hasOverallBench && reportExists) ? 'done' : (hasOverallBench || reportExists ? 'partial' : 'todo'), stText: (hasOverallBench && reportExists) ? '已完成' : (hasOverallBench || reportExists ? '部分完成' : '待执行') },
    ];
  }
  function renderPipeline() {
    const steps = pipelineSteps();
    const wrap = $('#pipeline');
    wrap.innerHTML = steps.map((st, i) => {
      const cls = st.st === 'done' ? 'sb-ok' : st.st === 'partial' ? 'sb-warn' : 'sb-pending';
      return `<div class="pipe-step">
        <div class="pipe-head"><span class="pipe-idx">第 ${i + 1} 步</span><span class="status-badge ${cls}">${esc(st.stText)}</span></div>
        <div class="pipe-title">${esc(st.title)}</div>
        <div class="pipe-desc">${esc(st.desc)}</div>
      </div>`;
    }).join('');
    const done = steps.filter((s) => s.st === 'done').length;
    $('#pipelineTag').textContent = `${done} / ${steps.length} 已完成`;
  }

  // ============================================================
  // 横评对比表
  // ============================================================
  function buildTableRows() {
    const records = state.benchmark?.records || [];
    const groups = new Map();
    records.forEach((r) => { const k = r.model || 'unknown'; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); });
    const rank = (r) => (r.map50_pct !== null && r.map50_pct !== undefined ? 4 : 0) + (r.onnx_fps !== null && r.onnx_fps !== undefined ? 2 : 0) + (r.mode === 'full' ? 1 : 0);
    const rows = [];
    const used = new Set();
    CORE_MODELS.forEach((meta) => {
      const list = (groups.get(meta.model) || []).slice().sort((a, b) => rank(b) - rank(a) || String(b.tested_at || '').localeCompare(String(a.tested_at || '')));
      const rep = list[0] || null;
      rows.push({ key: `core:${meta.model}`, meta, rec: rep, extra: false });
      list.slice(1).forEach((r, i) => rows.push({ key: `extra:${meta.model}:${i}`, meta: { ...meta, label: `${meta.label} · 附加测速`, tag: meta.tag }, rec: r, extra: true }));
      used.add(meta.model);
    });
    groups.forEach((list, model) => {
      if (used.has(model)) return;
      list.forEach((r, i) => rows.push({ key: `other:${model}:${i}`, meta: { model, label: displayName(r), tag: String(r.tag || model).slice(0, 8), nms_free: '—', batch: '—' }, rec: r, extra: true }));
    });
    return rows;
  }
  function filteredRows() {
    let rows = buildTableRows();
    if (state.tableFilter === 'evaluated') rows = rows.filter((r) => r.rec && (r.rec.map50_pct !== null && r.rec.map50_pct !== undefined || r.rec.onnx_fps !== null && r.rec.onnx_fps !== undefined));
    if (state.tableFilter === 'pending') rows = rows.filter((r) => !r.rec || !(r.rec.map50_pct !== null && r.rec.map50_pct !== undefined || r.rec.onnx_fps !== null && r.rec.onnx_fps !== undefined));
    const val = (r, f) => { const v = num(r.rec ? r.rec[f] : null); return v === null ? -Infinity : v; };
    if (state.tableSort === 'map_desc') rows.sort((a, b) => val(b, 'map50_pct') - val(a, 'map50_pct'));
    if (state.tableSort === 'onnx_fps_desc') rows.sort((a, b) => val(b, 'onnx_fps') - val(a, 'onnx_fps'));
    if (state.tableSort === 'params_asc') rows.sort((a, b) => { const x = num(a.rec?.params_m), y = num(b.rec?.params_m); return (x ?? Infinity) - (y ?? Infinity); });
    if (state.tableSort === 'speedup_desc') rows.sort((a, b) => (speedupOf(b.rec) ?? -Infinity) - (speedupOf(a.rec) ?? -Infinity));
    return rows;
  }
  function renderTable() {
    const rows = filteredRows();
    const tbody = $('#benchTbody');
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="10"><div class="empty-state"><b>暂无符合筛选条件的记录</b>${state.benchmark?.summary?.total ? '切换筛选条件查看其它模型' : '完成模型评测或加速测速后，这里会自动显示成绩'}</div></td></tr>`;
    } else {
      tbody.innerHTML = rows.map(({ key, meta, rec, extra }) => {
        const r = rec;
        const st = statusOfRecord(r);
        const expanded = state.expandedKey === key;
        const main = `<tr class="row-main${expanded ? ' expanded' : ''}" data-key="${esc(key)}" tabindex="0">
          <td><div class="model-cell"><span class="model-dot" style="background:${colorFor(meta.model)}"></span><div><div class="model-name">${esc(meta.label)}</div><div class="model-code">${esc(meta.model)}${extra ? ' · 附加记录' : ''}</div></div></div></td>
          <td class="num">${r ? fmt(r.params_m, 1) : '—'}</td>
          <td class="num">${r ? fmt(r.gflops, 1) : '—'}</td>
          <td class="num">${r && r.map50_pct !== null && r.map50_pct !== undefined ? `${fmt(r.map50_pct)}%` : '—'}</td>
          <td class="num">${r && r.map50_95_pct !== null && r.map50_95_pct !== undefined ? `${fmt(r.map50_95_pct)}%` : '—'}</td>
          <td class="num">${r && r.pytorch_fps !== null && r.pytorch_fps !== undefined ? fmt(r.pytorch_fps) : '—'}</td>
          <td class="num">${r && r.onnx_fps !== null && r.onnx_fps !== undefined ? fmt(r.onnx_fps) : '—'}</td>
          <td>${esc(meta.nms_free)}</td>
          <td><span class="status-badge ${st.cls}">${st.text}</span></td>
          <td><span class="chev" aria-hidden="true">▶</span></td>
        </tr>`;
        if (!expanded) return main;
        return main + detailRow(r);
      }).join('');
    }
    const s = state.benchmark?.summary;
    $('#tableFoot').textContent = s && s.total
      ? `评测类型：${(s.modes || []).map(modeCn).join(' / ') || '未知'} · 硬件：${(s.hardware || []).join(' / ') || '未知'} · 输入尺寸 ${s.imgsz ?? '—'} · 训练 ${s.epochs ?? '—'} 轮 · 更新于 ${shortTime(s.updated_at)}`
      : '暂无实测成绩。';
    $('#fpsChartTag').textContent = s?.modes?.includes('full') ? '正式评测' : s?.modes?.includes('smoke') ? '快速验证版' : '帧率对比';
  }
  // 从任意入口（Hero 模型卡片 / 总览速览表）跳到横评对比，并展开、高亮对应模型
  function focusModelInTable(model) {
    const target = buildTableRows().find((r) => !r.extra && r.meta.model === model)
      || buildTableRows().find((r) => r.meta.model === model);
    if (!target) return;
    if (state.tableFilter !== 'all') {
      state.tableFilter = 'all';
      $$('#tableFilterSeg .seg-item').forEach((x) => x.classList.toggle('active', x.dataset.filter === 'all'));
    }
    state.expandedKey = target.key;
    switchTab('table');
    renderTable();
    requestAnimationFrame(() => {
      const row = document.querySelector(`#benchTbody tr.row-main[data-key="${CSS.escape(target.key)}"]`);
      if (!row) return;
      row.classList.add('flash-row');
      row.scrollIntoView({ behavior: REDUCED_MOTION.matches ? 'auto' : 'smooth', block: 'center' });
      setTimeout(() => row.classList.remove('flash-row'), 1800);
    });
  }
  function detailRow(r) {
    if (!r) {
      return `<tr class="detail-row"><td colspan="10"><div class="detail-inner"><div class="detail-cell wide"><div class="dk">说明</div><div class="dv" style="font-family:inherit;font-weight:500">这个模型还没有实测成绩。完成评测或加速测速后，精度、帧率、参数量等数据会自动填入。</div></div></div></td></tr>`;
    }
    const w = pick(r, ['weights', 'pt_path', 'weight_path', 'pt', 'model_path']);
    const onnx = pick(r, ['onnx', 'onnx_path', 'onnx_model', 'exported_onnx', 'onnx_file']);
    const sp = speedupOf(r);
    const cells = [
      ['原版模型文件', w || '—', true],
      ['加速模型文件', onnx || '—', true],
      ['原版速度：平均 / 95% 分位', `${fmt(r.pt_mean_ms, 2)} / ${fmt(r.pt_p95_ms, 2)} ms`, false],
      ['加速版速度：平均 / 95% 分位', `${fmt(r.onnx_mean_ms, 2)} / ${fmt(r.onnx_p95_ms, 2)} ms`, false],
      ['文件体积：原版 / 加速版', `${fmt(r.pt_size_mb, 1)} / ${fmt(r.onnx_size_mb, 1)} MB`, false],
      ['速度提升倍数', sp !== null ? `${sp.toFixed(2)} 倍` : '—', false],
      ['加速运行引擎', r.onnx_provider || '—', false],
      ['硬件', r.hardware || '—', false],
      ['测试时间', shortTime(r.tested_at), false],
      ['评测类型', `${modeCn(r.mode)}${r.precision ? ` · ${String(r.precision).toUpperCase()} 精度` : ''} · 训练 ${r.epochs ?? '—'} 轮 · 输入尺寸 ${r.imgsz ?? '—'}`, false],
      ['数据集', r.dataset || '—', false],
      ['预热 / 测速次数', `${r.warmup ?? '—'} / ${r.iters ?? '—'}`, false],
    ];
    const html = cells.map(([dk, dv, wide]) => `<div class="detail-cell${wide ? ' wide' : ''}"><div class="dk">${dk}</div><div class="dv">${esc(dv)}</div></div>`).join('');
    const note = r.error ? `<div class="detail-note">异常信息：${esc(r.error)}</div>` : '';
    return `<tr class="detail-row"><td colspan="10"><div class="detail-inner">${html}${note}</div></td></tr>`;
  }

  // ============================================================
  // 柱状图（纯 SVG 自绘）
  // ============================================================
  function niceMax(v) {
    if (!(v > 0)) return 10;
    const exp = Math.floor(Math.log10(v));
    const base = Math.pow(10, exp);
    const f = v / base;
    const nf = f <= 1 ? 1 : f <= 1.5 ? 1.5 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 3 ? 3 : f <= 4 ? 4 : f <= 5 ? 5 : f <= 8 ? 8 : 10;
    return nf * base;
  }
  function renderCharts() {
    renderFpsChart();
    renderSizeChart();
  }
  function renderFpsChart() {
    const box = $('#fpsChart');
    const recs = (state.benchmark?.records || []).filter((r) => num(r.pytorch_fps) !== null || num(r.onnx_fps) !== null).slice(0, 8);
    if (!recs.length) {
      box.innerHTML = '<div class="empty-state"><b>尚无帧率记录</b>完成加速测速或模型横评后，这里会显示原版与加速版的双柱对比。</div>';
      return;
    }
    const W = 680, H = 300, M = { l: 46, r: 16, t: 22, b: 50 };
    const plotW = W - M.l - M.r, plotH = H - M.t - M.b;
    const all = recs.flatMap((r) => [num(r.pytorch_fps) || 0, num(r.onnx_fps) || 0]);
    const maxY = niceMax(Math.max(...all) * 1.18);
    const ticks = 4;
    let svg = `<div class="c-legend"><span><i style="background:#9cc7bc"></i>原版（PyTorch）</span><span><i style="background:var(--accent)"></i>加速版（ONNX）</span></div>`;
    svg += `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="原版与加速版每秒处理帧数对比柱状图">`;
    for (let i = 0; i <= ticks; i += 1) {
      const val = (maxY / ticks) * i;
      const y = M.t + plotH - (val / maxY) * plotH;
      svg += `<line class="c-grid" x1="${M.l}" y1="${y}" x2="${W - M.r}" y2="${y}"/>`;
      svg += `<text class="c-label num" x="${M.l - 8}" y="${y + 3.5}" text-anchor="end">${val >= 100 ? val.toFixed(0) : val.toFixed(val < 10 ? 1 : 0)}</text>`;
    }
    svg += `<line class="c-axis" x1="${M.l}" y1="${M.t + plotH}" x2="${W - M.r}" y2="${M.t + plotH}"/>`;
    svg += `<text class="c-label num" x="8" y="14" text-anchor="start">FPS</text>`;
    const band = plotW / recs.length;
    const bw = Math.min(24, band * 0.26);
    recs.forEach((r, i) => {
      const cx = M.l + band * i + band / 2;
      const pt = num(r.pytorch_fps) || 0, onnx = num(r.onnx_fps) || 0;
      const hPt = (pt / maxY) * plotH, hOnnx = (onnx / maxY) * plotH;
      const yPt = M.t + plotH - hPt, yOnnx = M.t + plotH - hOnnx;
      // PyTorch bar
      if (pt > 0) {
        svg += `<rect class="c-bar" x="${cx - bw - 3}" y="${yPt}" width="${bw}" height="${Math.max(0.5, hPt)}" rx="5" fill="#9cc7bc" style="animation-delay:${i * 50}ms"/>`;
        svg += `<text class="c-val" x="${cx - bw / 2 - 3}" y="${yPt - 5}" text-anchor="middle">${pt >= 100 ? pt.toFixed(0) : pt.toFixed(1)}</text>`;
      }
      if (onnx > 0) {
        svg += `<rect class="c-bar onnx" x="${cx + 3}" y="${yOnnx}" width="${bw}" height="${Math.max(0.5, hOnnx)}" rx="5" fill="var(--accent)" style="animation-delay:${i * 50 + 90}ms"/>`;
        svg += `<text class="c-val" x="${cx + bw / 2 + 3}" y="${yOnnx - 5}" text-anchor="middle">${onnx >= 100 ? onnx.toFixed(0) : onnx.toFixed(1)}</text>`;
      }
      const nm = shortLabel(r);
      svg += `<text class="c-label" x="${cx}" y="${H - M.b + 18}" text-anchor="middle" font-weight="700">${esc(nm)}</text>`;
      svg += `<text class="c-label num" x="${cx}" y="${H - M.b + 32}" text-anchor="middle" opacity=".75">${pt > 0 && onnx > 0 ? `${(onnx / pt).toFixed(2)}×` : '—'}</text>`;
    });
    svg += '</svg>';
    box.innerHTML = svg;
  }
  function renderSizeChart() {
    const box = $('#sizeChart');
    const recs = (state.benchmark?.records || []).filter((r) => num(r.pt_size_mb) !== null || num(r.onnx_size_mb) !== null).slice(0, 8);
    if (!recs.length) {
      box.innerHTML = '<div class="empty-state"><b>尚无体积记录</b>导出 ONNX 后会记录 .pt 与 .onnx 的文件体积（MB）。</div>';
      return;
    }
    const maxSize = Math.max(1, ...recs.flatMap((r) => [num(r.pt_size_mb) || 0, num(r.onnx_size_mb) || 0]));
    const reductions = [], speedups = [], onnxLats = [];
    let html = '';
    recs.forEach((r) => {
      const pt = num(r.pt_size_mb), onnx = num(r.onnx_size_mb);
      const ratio = pt && onnx ? (1 - onnx / pt) * 100 : null;
      if (ratio !== null) reductions.push(ratio);
      const sp = speedupOf(r); if (sp !== null) speedups.push(sp);
      const lat = num(r.onnx_mean_ms); if (lat !== null) onnxLats.push(lat);
      html += `<div class="size-row">
        <div class="sr-name">${esc(shortLabel(r))}<div class="muted" style="font-size:10.5px">${esc(displayName(r))}</div></div>
        <div class="size-bars">
          ${pt !== null ? `<div class="size-bar-track" title=".pt ${pt} MB"><div class="size-bar pt" style="width:${Math.max(3, (pt / maxSize) * 100)}%"></div></div>` : ''}
          ${onnx !== null ? `<div class="size-bar-track" title=".onnx ${onnx} MB"><div class="size-bar onnx" style="width:${Math.max(3, (onnx / maxSize) * 100)}%"></div></div>` : ''}
        </div>
        <div class="size-meta">${fmt(pt, 1)} → ${fmt(onnx, 1)} MB${ratio !== null ? `<br><b>-${ratio.toFixed(0)}%</b>` : ''}${sp !== null ? ` <b>⚡${sp.toFixed(2)}×</b>` : ''}</div>
      </div>`;
    });
    const avg = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;
    html += `<div class="size-foot">
      <div class="detail-cell"><div class="dk">平均体积缩减</div><div class="dv">${fmt(avg(reductions), 1)}${reductions.length ? '%' : ''}</div></div>
      <div class="detail-cell"><div class="dk">最大 ONNX/PT 加速比</div><div class="dv">${speedups.length ? Math.max(...speedups).toFixed(2) + ' ×' : '—'}</div></div>
      <div class="detail-cell"><div class="dk">最小 ONNX 延迟</div><div class="dv">${onnxLats.length ? Math.min(...onnxLats).toFixed(2) + ' ms' : '—'}</div></div>
    </div>`;
    box.innerHTML = html;
  }

  // ============================================================
  // 帕累托交互图
  // ============================================================
  const X_META = {
    latency_onnx: { label: '加速版单帧耗时（毫秒，越短越好）', unit: 'ms', key: (r) => num(r.onnx_mean_ms) ?? (num(r.onnx_fps) ? 1000 / num(r.onnx_fps) : null) },
    latency_pt: { label: '原版单帧耗时（毫秒，越短越好）', unit: 'ms', key: (r) => num(r.pt_mean_ms) ?? (num(r.pytorch_fps) ? 1000 / num(r.pytorch_fps) : null) },
    params: { label: '模型参数量（百万，越小越轻）', unit: 'M', key: (r) => num(r.params_m) },
  };
  const Y_META = {
    map50: { label: '精度 mAP@0.5（%，越高越好）', key: (r) => num(r.map50_pct) },
    map50_95: { label: '严格精度 mAP@0.5:0.95（%，越高越好）', key: (r) => num(r.map50_95_pct) },
  };
  function niceCeil(v) {
    if (!(v > 0)) return 1;
    const exp = Math.floor(Math.log10(v));
    const base = Math.pow(10, exp);
    const f = v / base;
    const nf = f <= 1 ? 1 : f <= 1.5 ? 1.5 : f <= 2 ? 2 : f <= 3 ? 3 : f <= 5 ? 5 : f <= 7 ? 7 : 10;
    return nf * base;
  }
  function buildParetoData() {
    const xDef = X_META[state.paretoX], yDef = Y_META[state.paretoY];
    const records = state.benchmark?.records || [];
    const ordered = records.map((r, i) => ({ r, i })).sort((a, b) => {
      const ia = CORE_MODELS.findIndex((m) => m.model === a.r.model);
      const ib = CORE_MODELS.findIndex((m) => m.model === b.r.model);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.i - b.i;
    });
    const pts = [];
    ordered.forEach(({ r }) => {
      const x = xDef.key(r), y = yDef.key(r);
      if (x === null || y === null) return;
      pts.push({ id: `${r.model}|${r.tested_at || pts.length}|${pts.length}`, r, x, y, color: colorFor(r.model) });
    });
    // 帕累托前沿：x 越小越好、y 越大越好
    const sorted = pts.slice().sort((a, b) => a.x - b.x || b.y - a.y);
    const frontier = new Set();
    let bestY = -Infinity;
    sorted.forEach((p) => { if (p.y > bestY + 1e-9) { frontier.add(p.id); bestY = p.y; } });
    return { pts, frontier, xDef, yDef, sortedFrontier: pts.filter((p) => frontier.has(p.id)).sort((a, b) => a.x - b.x) };
  }
  function renderPareto() {
    const stage = $('#paretoSvgWrap');
    if (!stage) return;
    const { pts, frontier, xDef, yDef, sortedFrontier } = buildParetoData();
    state.paretoPoints = pts;
    state.paretoFrontier = frontier;
    if (state.selectedPareto && !pts.some((p) => p.id === state.selectedPareto)) state.selectedPareto = null;

    const W = 860, H = 470, M = { l: 66, r: 30, t: 30, b: 60 };
    const plotW = W - M.l - M.r, plotH = H - M.t - M.b;
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="精度与延迟帕累托前沿散点图">`;
    // 网格
    for (let i = 0; i <= 4; i += 1) {
      const y = M.t + (plotH / 4) * i;
      svg += `<line class="p-grid" x1="${M.l}" y1="${y}" x2="${W - M.r}" y2="${y}"/>`;
      const x = M.l + (plotW / 4) * i;
      svg += `<line class="p-grid" x1="${x}" y1="${M.t}" x2="${x}" y2="${M.t + plotH}"/>`;
    }
    svg += `<line class="p-axis" x1="${M.l}" y1="${M.t + plotH}" x2="${W - M.r}" y2="${M.t + plotH}"/>`;
    svg += `<line class="p-axis" x1="${M.l}" y1="${M.t}" x2="${M.l}" y2="${M.t + plotH}"/>`;

    if (!pts.length) {
      svg += `<text class="p-empty-title" x="${W / 2}" y="${H / 2 - 18}">待实测 · 暂无同时具备精度与速度的数据点</text>`;
      svg += `<text class="p-empty-sub" x="${W / 2}" y="${H / 2 + 10}">完成模型横评与 ONNX 加速测速后，这里会自动生成帕累托前沿图</text>`;
      svg += `<text class="p-empty-sub" x="${W / 2}" y="${H / 2 + 30}">每个气泡代表一个模型，越靠左上越接近“又准又快”</text>`;
      svg += '</svg>';
      stage.innerHTML = svg;
      $('#paretoDetail').innerHTML = '<h3>选中模型</h3><p class="muted">暂无可视化数据点。数据就绪后点击气泡查看详情。</p>';
      $('#paretoFrontierList').innerHTML = '<li class="muted">暂无有效实测点</li>';
      $('#paretoNote').textContent = state.benchmark?.summary?.total
        ? '现有记录里缺少可以配对比较的指标（同时有精度和速度），暂时画不出气泡。'
        : '等待实测数据…完成评测或加速测速后自动生成。';
      return;
    }

    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const xMinRaw = Math.min(...xs), xMaxRaw = Math.max(...xs);
    const xPad = Math.max(0.6, (xMaxRaw - xMinRaw) * 0.22);
    const xMin = xMinRaw - xPad > 0 ? Math.max(0, xMinRaw - xPad) : 0;
    const xMax = niceCeil(xMaxRaw + xPad || 1);
    const yMinRaw = Math.min(...ys), yMaxRaw = Math.max(...ys);
    let yPad = Math.max(1.5, (yMaxRaw - yMinRaw) * 0.28);
    let yMin = Math.floor((yMinRaw - yPad) * 10) / 10;
    let yMax = Math.ceil((yMaxRaw + yPad) * 10) / 10;
    if (yMax - yMin < 6) { yMin = Math.max(0, yMinRaw - 3); yMax = Math.min(100.5, yMaxRaw + 3); }
    if (yMin < 0) yMin = 0;
    if (yMax > 100.5) yMax = 100.5;
    const sx = (v) => M.l + ((v - xMin) / (xMax - xMin || 1)) * plotW;
    const sy = (v) => M.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    // 刻度
    for (let i = 0; i <= 4; i += 1) {
      const span = xMax - xMin;
      const xv = xMin + (span / 4) * i;
      svg += `<text class="p-tick" x="${sx(xv)}" y="${M.t + plotH + 18}" text-anchor="middle">${xv >= 100 ? xv.toFixed(0) : xv.toFixed(span < 10 ? 1 : 0)}</text>`;
      const yv = yMin + ((yMax - yMin) / 4) * i;
      svg += `<text class="p-tick" x="${M.l - 10}" y="${sy(yv) + 3.5}" text-anchor="end">${yv.toFixed(yv < 10 ? 1 : 0)}</text>`;
    }
    svg += `<text class="p-axis-title" x="${M.l + plotW / 2}" y="${H - 14}" text-anchor="middle">${esc(xDef.label)}</text>`;
    svg += `<text class="p-axis-title" transform="translate(16 ${M.t + plotH / 2}) rotate(-90)" text-anchor="middle">${esc(yDef.label)}</text>`;

    // 前沿虚线
    const frontPts = sortedFrontier.map((p) => p);
    if (frontPts.length >= 2) {
      const d = frontPts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(2)} ${sy(p.y).toFixed(2)}`).join(' ');
      svg += `<path class="p-frontier" d="${d}"/>`;
    }

    // 气泡几何预计算：用于判断两个气泡是否互相重叠（重叠时标签外置，避免白字叠白字）
    const geo = {};
    pts.forEach((p) => {
      const params = num(p.r.params_m) || 12;
      geo[p.id] = { cx: sx(p.x), cy: sy(p.y), rad: Math.max(12, Math.min(26, 9 + Math.sqrt(params) * 3.0)) };
    });
    const crowdedIds = pts.filter((p) => pts.some((q) => q.id !== p.id
      && Math.hypot(geo[q.id].cx - geo[p.id].cx, geo[q.id].cy - geo[p.id].cy) < geo[p.id].rad + geo[q.id].rad + 3)).map((p) => p.id);
    const crowdedRank = {};
    crowdedIds.slice().sort((a, b) => geo[a].cx - geo[b].cx).forEach((id, i) => { crowdedRank[id] = i; });
    // 气泡（按 x 从小到大绘制，前沿点最后绘制在最上层）
    const drawOrder = pts.slice().sort((a, b) => Number(frontier.has(a.id)) - Number(frontier.has(b.id)));
    drawOrder.forEach((p) => {
      const { cx, cy, rad } = geo[p.id];
      const isFront = frontier.has(p.id);
      const delay = pts.indexOf(p) * 70;
      const sel = state.selectedPareto === p.id;
      const crowded = p.id in crowdedRank;
      const k = crowdedRank[p.id] ?? 0;
      const n = crowdedIds.length;
      const lx = crowded ? cx + (k - (n - 1) / 2) * 26 : cx;
      const ly = crowded ? cy - rad - 7 : cy + 3.6;
      const label = crowded
        ? `<text class="p-plabel-out" x="${lx}" y="${ly}" text-anchor="middle" style="font-size:10px;font-weight:800;pointer-events:none;stroke:var(--bg);stroke-width:3px;paint-order:stroke;fill:var(--ink)">${esc(shortLabel(p.r))}</text>`
        : `<text class="p-plabel" x="${lx}" y="${ly}" text-anchor="middle" fill="#fffdf9" style="font-size:${rad < 15 ? 9 : 10.5}px;font-weight:800;pointer-events:none">${esc(shortLabel(p.r))}</text>`;
      svg += `<g class="p-point${sel ? ' selected' : ''}" data-id="${esc(p.id)}" tabindex="0" role="button" aria-label="${esc(displayName(p.r))} 精度 ${p.y.toFixed(1)}%，横轴 ${p.x.toFixed(1)}${xDef.unit}">
        <circle class="p-hit" cx="${cx}" cy="${cy}" r="${rad + 8}" fill="transparent"/>
        <circle class="p-halo" cx="${cx}" cy="${cy}" r="${rad + 4.5}"/>
        <circle class="p-bubble" cx="${cx}" cy="${cy}" r="${rad}" fill="${p.color}" fill-opacity="${isFront ? 0.9 : 0.68}" stroke="${isFront ? '#c96a3f' : p.color}" stroke-width="${isFront ? 2.4 : 1.2}" style="animation-delay:${delay}ms"/>
        ${label}
      </g>`;
    });
    svg += '</svg>';
    stage.innerHTML = svg;

    // 前沿列表
    $('#paretoFrontierList').innerHTML = sortedFrontier.length
      ? sortedFrontier.map((p) => `<li><span>${esc(displayName(p.r))}</span><b>${p.y.toFixed(1)}% · ${p.x.toFixed(1)}${xDef.unit}</b></li>`).join('')
      : '<li class="muted">暂无有效实测点</li>';
    // 说明
    const s = state.benchmark?.summary || {};
    $('#paretoNote').textContent = `横轴是${xDef.label.split('（')[0]}，纵轴是${yDef.label.split('（')[0]}；气泡越大，模型参数越多。橙色描边并用虚线相连的点，就是不会被其他模型全面超越的「最优候选」。评测类型：${(s.modes || []).map(modeCn).join(' / ') || '未知'} · 硬件：${(s.hardware || []).join(' / ') || '未知'} · 输入尺寸 ${s.imgsz ?? '—'} · 训练 ${s.epochs ?? '—'} 轮。`;
    renderParetoDetail(state.selectedPareto);
  }
  function renderParetoDetail(id) {
    const box = $('#paretoDetail');
    const p = state.paretoPoints.find((it) => it.id === id);
    if (!p) {
      box.innerHTML = '<h3>选中模型</h3><p class="muted">点击图中气泡查看该模型的精度、延迟与参数明细。</p>';
      return;
    }
    const r = p.r;
    const rows = [
      ['精度 mAP@0.5', r.map50_pct !== null && r.map50_pct !== undefined ? `${fmt(r.map50_pct)}%` : '—'],
      ['严格精度 mAP@0.5:0.95', r.map50_95_pct !== null && r.map50_95_pct !== undefined ? `${fmt(r.map50_95_pct)}%` : '—'],
      ['加速版单帧耗时', num(r.onnx_mean_ms) !== null ? `${fmt(r.onnx_mean_ms, 2)} ms` : '—'],
      ['加速版帧率', r.onnx_fps !== null && r.onnx_fps !== undefined ? fmt(r.onnx_fps) : '—'],
      ['原版帧率', r.pytorch_fps !== null && r.pytorch_fps !== undefined ? fmt(r.pytorch_fps) : '—'],
      ['参数量 / 计算量', `${fmt(r.params_m, 1)} M / ${fmt(r.gflops, 1)} GFLOPs`],
      ['免后处理', coreMeta(r.model)?.nms_free || '—'],
      ['评测类型 / 硬件', `${modeCn(r.mode)} / ${r.hardware || '—'}`],
    ];
    box.innerHTML = `<h3>${esc(displayName(r))}${state.paretoFrontier.has(p.id) ? ' <span class="tag" style="margin-left:4px">最优候选</span>' : ''}</h3>` + rows.map(([k, v]) => `<div class="detail-kv"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('');
  }
  function tooltipHtml(p) {
    const r = p.r;
    const xDef = X_META[state.paretoX], yDef = Y_META[state.paretoY];
    return `<b>${esc(displayName(r))}${state.paretoFrontier.has(p.id) ? ' · 最优候选' : ''}</b>
      <div class="tt-row"><span>${esc(yDef.label.split('（')[0])}</span><span>${p.y.toFixed(2)}%</span></div>
      <div class="tt-row"><span>${esc(xDef.label.split('（')[0])}</span><span>${p.x.toFixed(2)} ${esc(xDef.unit)}</span></div>
      <div class="tt-row"><span>加速版 / 原版帧率</span><span>${fmt(r.onnx_fps)} / ${fmt(r.pytorch_fps)}</span></div>
      <div class="tt-row"><span>参数量</span><span>${fmt(r.params_m, 1)} M</span></div>
      <div class="tt-row"><span>评测类型 · 硬件</span><span>${esc(modeCn(r.mode))} · ${esc((r.hardware || '—').slice(0, 18))}</span></div>`;
  }
  function showParetoTip(id, clientX, clientY) {
    const tip = $('#paretoTooltip'), stage = $('#paretoStage');
    const p = state.paretoPoints.find((it) => it.id === id);
    if (!p) return;
    tip.innerHTML = tooltipHtml(p);
    tip.hidden = false;
    const sr = stage.getBoundingClientRect();
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = clientX - sr.left + 16, top = clientY - sr.top - th - 12;
    if (left + tw > sr.width - 8) left = clientX - sr.left - tw - 16;
    if (top < 8) top = clientY - sr.top + 16;
    left = Math.max(8, Math.min(left, sr.width - tw - 8));
    tip.style.left = `${left}px`; tip.style.top = `${top}px`;
  }
  function hideParetoTip() { const tip = $('#paretoTooltip'); if (tip) tip.hidden = true; }
  function selectPareto(id) {
    state.selectedPareto = id;
    $$('.p-point', $('#paretoSvgWrap')).forEach((g) => g.classList.toggle('selected', g.dataset.id === id));
    renderParetoDetail(id);
  }
  async function refreshParetoPng(silent = false) {
    if (state.paretoLoading) return;
    state.paretoLoading = true;
    const btn = $('#btnRefreshPareto');
    if (btn) btn.classList.add('loading');
    try {
      const r = await api('/api/pareto/refresh', { method: 'POST' });
      state.pngTs = Date.now();
      renderPng();
      if (!silent) toast(r.ok ? '对比图已按最新数据重新生成' : '重新生成没有成功，请稍后再试', r.ok ? 'ok' : 'error');
      await refreshDeliverables();
    } catch (e) {
      toast(e.message, 'error');
    } finally {
      state.paretoLoading = false;
      if (btn) btn.classList.remove('loading');
    }
  }
  function renderPng() {
    const box = $('#paretoPngBox');
    const exists = !!state.benchmark?.summary?.pareto_exists;
    const link = $('#paretoPngLink');
    const url = `/api/pareto.png?t=${state.pngTs}`;
    if (link) link.href = url;
    if (!exists) {
      box.innerHTML = '<div class="empty-state"><b>高清图尚未生成</b>点击上方的「重新生成图」即可生成。</div>';
      return;
    }
    const img = new Image();
    img.alt = '五代 YOLO 精度与速度帕累托对比图';
    img.src = url;
    img.onerror = () => { box.innerHTML = '<div class="empty-state"><b>图片加载失败</b>点击「重新生成图」重试</div>'; };
    box.innerHTML = '';
    box.appendChild(img);
  }

  // ============================================================
  // 导出测速面板
  // ============================================================
  function renderRuntime() {
    const rt = state.health?.runtime;
    const tag = $('#runtimeTag'), callout = $('#runtimeCallout'), devSel = $('#expDevice'), halfBtn = $('#expHalfToggle');
    if (!rt) {
      tag.textContent = state.health ? '设备未知' : '服务未连接';
      callout.textContent = state.health ? '暂时读不到当前设备信息。' : '评测服务未连接，暂时读不到当前设备信息。';
      return;
    }
    const cuda = !!rt.torch?.cuda_available;
    tag.textContent = cuda ? `显卡已就绪 · ${rt.torch.device || 'GPU'}` : '仅处理器';
    tag.classList.toggle('warn', !cuda);
    callout.innerHTML = cuda
      ? `<b>显卡加速已就绪：</b>${esc(rt.torch.device || 'GPU')}。导出与测速会默认使用显卡，并开启 FP16 半精度，速度更快、体积更小。`
      : '<b>当前设备没有检测到可用显卡：</b>只能用处理器测速（速度会慢很多），半精度加速会自动关闭。如需正式成绩，请在带 NVIDIA 显卡的电脑上重新测速。';
    // 设备选项
    const opt0 = devSel.querySelector('option[value="0"]');
    if (opt0) { opt0.disabled = !cuda; opt0.textContent = cuda ? '显卡加速（GPU）' : '显卡不可用'; }
    if (!cuda) devSel.value = 'cpu';
    if (!cuda) {
      state.export.half = false;
      halfBtn.setAttribute('aria-checked', 'false');
      halfBtn.disabled = true;
      $('#halfHint').textContent = '当前设备没有可用显卡，半精度自动关闭';
    } else {
      halfBtn.disabled = false;
      $('#halfHint').textContent = '速度更快、体积更小，需要显卡支持';
    }
    updateCmdPreview();
  }
  function currentTarget() {
    const sel = $('#weightSelect')?.value || '';
    if (!sel || sel === '__custom__') return '';
    return sel;
  }
  function modelLabelOf(target) {
    const t = String(target || '');
    if (!t) return '（未选择）';
    const bn = baseName(t);
    if (t.replace(/\\/g, '/').replace(/\/+$/, '') === 'weights' && !/\.pt$/i.test(t)) return '全部模型（逐个测速）';
    const hit = CORE_MODELS.find((m) => new RegExp(`(^|[^a-z0-9])${m.tag}([^a-z0-9]|$)`, 'i').test(bn)
      || new RegExp(`results[/\\\\]m5[/\\\\]${m.tag}[/\\\\]`, 'i').test(t)
      || bn.toLowerCase().includes(m.model.toLowerCase()));
    return hit ? `${hit.label}（${bn}）` : bn;
  }
  function renderWeights() {
    const sel = $('#weightSelect');
    if (!sel) return;
    const items = state.weights?.items || [];
    const prev = sel.value;
    let html = '';
    if (items.length) {
      html += items.map((it) => {
        const meta = CORE_MODELS.find((m) => new RegExp(`(^|[^a-z0-9])${m.tag}([^a-z0-9]|$)`, 'i').test(it.name) || new RegExp(`results[/\\\\]m5[/\\\\]${m.tag}[/\\\\]`, 'i').test(it.path) || String(it.model || '').toLowerCase().includes(m.model));
        return `<option value="${esc(it.path)}">${esc(meta ? meta.label : it.name)}（${esc(it.name)} · ${esc(it.size_mb)} MB）</option>`;
      }).join('');
    } else {
      html += '<option value="">（暂无可用的模型文件）</option>';
    }
    html += '<option value="weights/">全部模型 · 逐个加速测速</option>';
    sel.innerHTML = html;
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) sel.value = prev;
    else {
      const pref = items.find((it) => /V26n/i.test(it.path) && /best\.pt$/i.test(it.path)) || items.find((it) => /v26n/i.test(it.model) || /v26n/i.test(it.path)) || items[0];
      sel.value = pref ? pref.path : (items.length ? items[0].path : '');
    }
    $('#weightHint').textContent = items.length
      ? `已找到 ${items.length} 个训练好的模型，当前选择：${modelLabelOf(currentTarget())}。`
      : '还没有找到训练好的模型文件（.pt）。把模型的 best.pt 放到 results/m5/V26n/weights/ 或 weights/ 后点「刷新实时数据」即可测速；横评对比、帕累托前沿与交付验收不受影响，可照常查看。';
    updateCmdPreview();
  }
  function exportParams() {
    const imgsz = parseInt($('#expImgsz').value, 10);
    const warmup = parseInt($('#expWarmup').value, 10);
    const iters = parseInt($('#expIters').value, 10);
    const device = $('#expDevice').value === 'cpu' ? 'cpu' : '0';
    const cuda = !!state.health?.runtime?.torch?.cuda_available;
    const half = state.export.half && device !== 'cpu' && cuda;
    return {
      target: currentTarget(), imgsz: Number.isFinite(imgsz) ? imgsz : 640,
      device, warmup: Number.isFinite(warmup) ? warmup : 20, iters: Number.isFinite(iters) ? iters : 100,
      half, deliver_v26n: !!state.export.deliver,
    };
  }
  function updateCmdPreview() {
    const pre = $('#cmdPreviewText');
    if (!pre) return;
    const p = exportParams();
    const parts = ['python', 'members/m5_bench/export_and_bench.py', p.target || '<权重.pt 或目录>', String(p.imgsz), '--device', p.device, '--warmup', String(p.warmup), '--iters', String(p.iters), p.half ? '--half' : '--no-half'];
    if (p.deliver_v26n) parts.push('--deliver-v26n');
    pre.textContent = parts.join(' ');
  }
  function setTaskState(status) {
    const el = $('#taskState');
    el.className = `task-state ${status}`;
    el.textContent = { idle: '空闲', running: '测速中…', succeeded: '已完成', failed: '未完成' }[status] || status;
  }
  function friendlyError(raw) {
    const s = String(raw || '').trim().split('\n').filter(Boolean).pop() || '';
    if (/No detection \.pt weights found/i.test(s)) return '所选位置没有找到可用的模型文件（.pt）。请换一个已经训练好的模型再试。';
    if (/CUDA out of memory|out of memory/i.test(s)) return '显卡显存不足。请把输入图片尺寸调小（例如 320），或减少测速次数后重试。';
    if (/No such file or directory/i.test(s)) return '找不到需要的文件，请确认所选的模型文件是否还在原来的位置。';
    if (/Permission denied/i.test(s)) return '文件没有读写权限，请换个位置或关闭正在占用它的程序后重试。';
    return s.length > 120 ? `${s.slice(0, 117)}…` : (s || '测速过程没有正常结束，请稍后重试。');
  }
  function friendlyLogs(task) {
    const out = [];
    const logs = task.logs || [];
    for (const raw of logs) {
      const line = String(raw || '').trim();
      if (!line) continue;
      const sec = line.match(/^=+\s*(.+?)\s*·\s*(\d+)\s*px\s*·\s*(.+?)\s*=+$/);
      if (sec) { out.push({ cls: 'term-hi', text: `开始处理模型：${sec[1]}（输入尺寸 ${sec[2]}，设备 ${sec[3]}）` }); continue; }
      if (/^\[提示\]/.test(line)) {
        if (/CPU 不支持 FP16/i.test(line)) out.push({ cls: 'term-warn', text: '当前设备不支持半精度加速，已自动改用标准精度（FP32）继续测速。' });
        else out.push({ cls: 'term-warn', text: line.replace(/^\[提示\]\s*/, '') });
        continue;
      }
      const pt = line.match(/^\[PyTorch\]\s*([\d.]+)\s*MB\s*·\s*mean\s*([\d.]+)\s*ms\s*·\s*p95\s*([\d.]+)\s*ms\s*·\s*([\d.]+)\s*FPS/i);
      if (pt) { out.push({ cls: 'term-ok', text: `原版模型（PyTorch）测速完成：平均 ${pt[2]} 毫秒/帧，95% 的帧不超过 ${pt[3]} 毫秒；每秒 ${pt[4]} 帧；文件 ${pt[1]} MB。` }); continue; }
      const ox = line.match(/^\[ONNX\s*(FP16|FP32)\]\s*([\d.]+)\s*MB\s*·\s*mean\s*([\d.]+)\s*ms\s*·\s*p95\s*([\d.]+)\s*ms\s*·\s*([\d.]+)\s*FPS/i);
      if (ox) { out.push({ cls: 'term-ok', text: `加速版模型（ONNX ${ox[1]}）测速完成：平均 ${ox[3]} 毫秒/帧，95% 的帧不超过 ${ox[4]} 毫秒；每秒 ${ox[5]} 帧；文件 ${ox[2]} MB。` }); continue; }
      const gain = line.match(/^\[gain\]\s*([\d.]+)x speed\s*·\s*size\s*([\d.]+)x/i);
      if (gain) { out.push({ cls: 'term-hi', text: `加速收益：速度提升约 ${gain[1]} 倍；加速版文件体积约为原版的 ${gain[2]} 倍。` }); continue; }
      const dl = line.match(/^\[deliver\]\s*(.+)$/i);
      if (dl) { out.push({ cls: 'term-hi', text: `已生成正式交付模型：${baseName(dl[1].trim())}（YOLO26n 的加速版）` }); continue; }
      const fl = line.match(/^\[失败\]\s*(.*)$/);
      if (fl) { out.push({ cls: 'term-err', text: `这个模型没有处理成功：${friendlyError(fl[1])}` }); continue; }
      if (/^Traceback|^\s+File "|^\s+raise |^\[cmd\]|^Benchmark summary saved/i.test(line)) continue;
      if (/Error:|Exception:/i.test(line)) { out.push({ cls: 'term-err', text: friendlyError(line) }); continue; }
    }
    const seen = new Set();
    const uniq = out.filter((x) => { if (seen.has(x.text)) return false; seen.add(x.text); return true; });
    if (task.status === 'failed' && !uniq.some((x) => x.cls === 'term-err')) {
      const raw = (logs || []).slice(-1)[0] || task.error || '';
      uniq.push({ cls: 'term-err', text: `没有成功：${friendlyError(raw)}` });
    }
    return uniq;
  }
  function renderTerminal(task) {
    const term = $('#taskTerminal');
    if (!task) {
      term.innerHTML = '<div class="term-line term-muted">// 还没有开始测速。选好模型后点击「开始导出并测速」。</div>';
      return;
    }
    const items = friendlyLogs(task);
    if (!items.length) items.push({ cls: 'term-muted', text: task.status === 'running' ? '正在准备模型，请稍候…' : '本次任务没有产生可读的进度信息。' });
    const lines = items.map((it) => `<div class="term-line ${it.cls}">${esc(it.text)}</div>`);
    if (task.status === 'running') lines.push('<div class="term-line term-muted">… 正在测速，请稍候</div>');
    else if (task.status === 'succeeded') lines.push(`<div class="term-line term-ok">全部完成 ✓ ${esc(shortTime(task.finished_at))}</div>`);
    else if (task.status === 'failed') lines.push(`<div class="term-line term-err">本次测速未完成。${esc(shortTime(task.finished_at))}</div>`);
    term.innerHTML = lines.join('');
    term.scrollTop = term.scrollHeight;
  }
  function renderTaskHistory() {
    const list = $('#taskHistoryList');
    if (!list) return;
    const items = state.tasks || [];
    if (!items.length) { list.innerHTML = '<li class="muted">暂无记录</li>'; return; }
    list.innerHTML = items.slice(0, 8).map((t) => {
      const target = (t.command || [])[2] || '';
      const title = target ? (String(target).replace(/\/+$/, '') === 'weights' ? '全部模型 · 逐个测速' : `${modelLabelOf(target).split('（')[0]} · 加速测速`) : '加速测速';
      const when = shortTime(t.finished_at || t.started_at || t.created_at || t.created);
      return `<li class="task-item" data-task-id="${esc(t.id)}">
        <span class="ti-main">${esc(title)}<span class="muted" style="margin-left:6px;font-weight:500">${esc(when)}</span></span>
        <span class="status-badge ${t.status === 'succeeded' ? 'sb-ok' : t.status === 'failed' ? 'sb-fail' : 'sb-warn'}">${t.status === 'succeeded' ? '已完成' : t.status === 'failed' ? '未完成' : '测速中'}</span>
      </li>`;
    }).join('');
  }
  async function followTask(taskId) {
    clearTimeout(state.pollTimer);
    state.currentTask = { id: taskId, status: 'running', logs: [], command: state.currentTask?.command || [] };
    setTaskState('running');
    let first = true;
    const tick = async () => {
      try {
        const r = await api(`/api/tasks/${encodeURIComponent(taskId)}`);
        const task = r.task;
        state.currentTask = task;
        renderTerminal(task);
        setTaskState(task.status);
        if (task.status === 'running') { state.pollTimer = setTimeout(tick, 750); return; }
        clearTimeout(state.pollTimer);
        renderTerminal(task);
        if (task.status === 'succeeded') {
          toast('导出与测速完成，正在刷新成绩与对比图…');
          await Promise.allSettled([refreshCore(), refreshTasks(), refreshWeights()]);
          await refreshParetoPng(true);
        } else {
          toast(task.error ? friendlyError(task.error) : '本次测速没有成功，请查看左侧的进度提示。', 'error', 4600);
          refreshTasks();
        }
      } catch (e) {
        if (first && e.status === 404) { toast('找不到这次测速记录（服务可能重启过），请重新开始。', 'warn'); setTaskState('idle'); return; }
        state.pollTimer = setTimeout(tick, 1200);
      } finally { first = false; }
    };
    tick();
  }
  async function submitExport(e) {
    e.preventDefault();
    const p = exportParams();
    if (!p.target) { toast('请先选择一个要加速的模型', 'warn'); return; }
    if (!(p.imgsz >= 32 && p.imgsz <= 1280)) { toast('输入图片尺寸需在 32~1280 之间', 'warn'); return; }
    if (!(p.warmup >= 0 && p.warmup <= 100)) { toast('预热次数需在 0~100 之间', 'warn'); return; }
    if (!(p.iters >= 1 && p.iters <= 500)) { toast('测速次数需在 1~500 之间', 'warn'); return; }
    const btn = $('#expSubmitBtn');
    btn.classList.add('loading');
    try {
      const r = await api('/api/tasks/export-bench', { method: 'POST', body: JSON.stringify(p) });
      const task = r.task;
      $('#taskTerminal').innerHTML = '<div class="term-line term-muted">… 任务已提交，正在准备模型</div>';
      state.currentTask = { ...task, command: task.command || [] };
      renderTaskHistory();
      await refreshTasks();
      await followTask(task.id);
    } catch (err) {
      toast(friendlyError(err.message || '提交测速任务没有成功'), 'error', 4600);
      btn.classList.remove('loading');
    }
  }

  // ============================================================
  // 整体联调
  // ============================================================
  async function probeOverall(silent = false) {
    const btn = $('#btnProbeOverall');
    btn.classList.add('loading');
    try {
      const res = await api('/api/overall/health');
      state.overallHealth = res;
      renderOverallStatus();
      if (!silent) {
        if (res.online) toast('主系统在线，四个场景的状态已更新', 'ok', 3200);
        else toast(`${res.error || '主系统当前未开启'} · 不影响评测与交付`, 'warn', 4200);
      }
    } catch (e) {
      state.overallHealth = { online: false, error: '暂时连不上评测服务', hint: '请确认评测页面对应的服务仍在运行，然后刷新页面重试。' };
      renderOverallStatus();
      if (!silent) toast('检查失败：评测服务可能已停止', 'error', 3600);
    } finally { btn.classList.remove('loading'); }
  }
  function backendCn(be) {
    const s = String(be || '').toLowerCase();
    if (s === 'onnx') return 'ONNX 加速';
    if (!be || be === '—') return '—';
    return '标准模式';
  }
  function renderOverallStatus() {
    const box = $('#overallStatus'), tbody = $('#overallSceneTbody');
    const res = state.overallHealth;
    if (!res) {
      box.innerHTML = '<span class="status-badge sb-pending">尚未检查</span><span class="muted">点击右上角「检查主系统状态」，看看主系统是否在线、是否已经用上加速模型。</span>';
      tbody.innerHTML = '<tr><td colspan="4" class="muted">点击「检查主系统状态」查看四个场景的配置</td></tr>';
      return;
    }
    if (!res.online) {
      box.innerHTML = `<span class="status-badge sb-fail">未开启</span><span class="muted">${esc(res.error || '主系统当前没有运行')}</span><br><span class="muted">${esc(res.hint || '这是可选的联动检查：主系统不开，不影响横评对比、帕累托前沿、ONNX 加速测速与交付验收。')}</span>`;
      tbody.innerHTML = '<tr><td colspan="4" class="muted">主系统未开启，暂时读不到四个场景的配置</td></tr>';
      return;
    }
    const h = res.health || {};
    const backend = h.backend || h.scenes?.elevator?.backend || '';
    box.innerHTML = `<span class="status-badge sb-ok">在线</span><span class="muted">主系统响应耗时 ${fmt(res.latency_ms, 1)} 毫秒</span>`
      + (String(backend).toLowerCase() === 'onnx'
        ? ' <span class="status-badge sb-ok">ONNX 加速已生效</span>'
        : ' <span class="status-badge sb-warn">当前使用标准模式（尚未切到加速模型）</span>');
    const scenes = h.scenes;
    if (scenes && typeof scenes === 'object' && Object.keys(scenes).length) {
      tbody.innerHTML = Object.entries(scenes).map(([name, sc]) => {
        const s = sc || {};
        const mf = s.model_file || s.model || s.weights || '—';
        const be = s.backend || '—';
        const im = s.imgsz ?? '—';
        return `<tr><td><b>${esc(SCENE_CN[name] || name)}</b></td><td class="mono" style="font-size:11.5px">${esc(baseName(mf))}</td><td><span class="status-badge ${String(be).toLowerCase() === 'onnx' ? 'sb-ok' : 'sb-warn'}">${esc(backendCn(be))}</span></td><td class="num">${esc(im)}</td></tr>`;
      }).join('');
    } else {
      tbody.innerHTML = '<tr><td colspan="4" class="muted">主系统在线，但没有返回四个场景的配置信息。</td></tr>';
    }
  }
  async function runOverallBench(e) {
    e.preventDefault();
    const payload = {
      scene: $('#obScene').value, iters: parseInt($('#obIters').value, 10), warmup: parseInt($('#obWarmup').value, 10),
      conf: parseFloat($('#obConf').value), verify: false,
    };
    if (!(payload.iters >= 1 && payload.iters <= 200)) { toast('测试次数需在 1~200 之间', 'warn'); return; }
    if (!(payload.warmup >= 0 && payload.warmup <= 50)) { toast('预热次数需在 0~50 之间', 'warn'); return; }
    if (!(payload.conf >= 0.1 && payload.conf <= 0.9)) { toast('置信度阈值需在 0.10~0.90 之间', 'warn'); return; }
    const btn = $('#btnRunOverallBench');
    btn.classList.add('loading');
    const box = $('#overallBenchResult');
    box.innerHTML = '<div class="empty-state"><b>实测进行中…</b>正在用真实图片向主系统发起请求，请稍候</div>';
    try {
      const r = await api('/api/overall/bench', { method: 'POST', body: JSON.stringify(payload) });
      state.overallBench = r.result;
      renderOverallBench();
      toast(`实测完成：纯识别 ${fmt(r.result.model_fps)} 帧/秒，整机响应平均 ${fmt(r.result.http_e2e_mean_ms, 1)} 毫秒`);
      if (state.overallHealth && !state.overallHealth.health) probeOverall(true);
      refreshDeliverables();
    } catch (err) {
      const msg = err.status === 503 ? '主系统当前未开启，暂时没法实测响应速度。' : friendlyError(err.message || '实测没有成功');
      box.innerHTML = `<div class="empty-state"><b>实测未完成</b>${esc(msg)}</div>`;
      toast(msg, 'error', 4600);
    } finally { btn.classList.remove('loading'); }
  }
  function renderOverallBench() {
    const box = $('#overallBenchResult');
    const r = state.overallBench;
    if (!r) { box.innerHTML = '<p class="muted">还没有实测结果。主系统开启后点击「开始响应速度实测」。</p>'; return; }
    const first = r.first_response || {};
    const metrics = [
      ['整机响应平均耗时', `${fmt(r.http_e2e_mean_ms, 2)} ms`], ['整机响应 95% 分位', `${fmt(r.http_e2e_p95_ms, 2)} ms`],
      ['纯识别平均耗时', `${fmt(r.model_infer_mean_ms, 2)} ms`], ['纯识别 95% 分位', `${fmt(r.model_infer_p95_ms, 2)} ms`],
      ['纯识别帧率', `${fmt(r.model_fps, 2)} 帧/秒`], ['整机吞吐', `${fmt(r.http_fps, 2)} 次/秒`],
    ];
    const det = first.detections_count;
    box.innerHTML = `<div class="result-metrics">${metrics.map(([k, v]) => `<div class="detail-cell"><div class="dk">${k}</div><div class="dv">${esc(v)}</div></div>`).join('')}</div>
      <div class="callout">场景 <b>${esc(SCENE_CN[r.scene] || r.scene || '—')}</b> · 测试图片 <b>${esc(baseName(r.image) || '—')}</b> · 测试 ${esc(r.iters)} 次（预热 ${esc(r.warmup)} 次）· 置信度阈值 ${esc(r.conf)} · 识别模型 <b>${esc(modelLabelOf(first.model_file) || '—')}</b> · 输入尺寸 ${esc(first.imgsz ?? '—')} · 识别到目标 ${esc(det ?? '—')} 个 · 触发提醒 ${esc(first.alerts_count ?? '—')} 条 · ${esc(shortTime(r.tested_at))}</div>`;
  }
  function renderIntegration() {
    const wrap = $('#integrationSteps');
    if (!wrap || wrap.dataset.ready === '1') return;
    wrap.dataset.ready = '1';
    const steps = [
      { t: '生成加速模型', d: '把五个模型统一转成 ONNX 加速格式，并把表现最好的 YOLO26n 加速版设为正式交付模型。' },
      { t: '主系统自动识别', d: '主系统会根据模型文件自动选择运行方式：指向加速模型时即以 ONNX 模式运行，返回结果的结构完全不变，界面与业务代码都不需要改动。' },
      { t: '实测整机响应', d: '用验证集里的真实图片走一遍完整请求链路，分别记录纯模型识别耗时与整机响应耗时，写入实验报告。' },
    ];
    wrap.innerHTML = steps.map((s, i) => `<div class="int-step"><h4><i>${i + 1}</i>${esc(s.t)}</h4><p>${esc(s.d)}</p></div>`).join('');
  }
  async function loadOverallLast() {
    try {
      const r = await api('/api/overall/bench');
      if (r.result) { state.overallBench = r.result; renderOverallBench(); }
    } catch (e) { /* ignore */ }
  }

  // ============================================================
  // 交付验收 & 报告
  // ============================================================
  function renderDeliveryAll() {
    const del = state.deliverables;
    if (!del) {
      $('#progressCount').textContent = '— / —';
      $('#deliverablesGrid').innerHTML = '<div class="empty-state"><b>无法读取交付物清单</b>成员5 后端离线或尚未启动。</div>';
      return;
    }
    const items = del.items || [];
    const sum = del.summary || { required_total: 0, required_present: 0 };
    const pct = sum.required_total ? (sum.required_present / sum.required_total) * 100 : 0;
    $('#progressFill').style.width = `${pct}%`;
    $('#progressCount').textContent = `${sum.required_present} / ${sum.required_total}`;

    // 验收目标
    const s = state.benchmark?.summary;
    const evaluated = s ? s.evaluated : 0, expected = s ? s.core_expected : 5;
    const modesArr = s?.modes || [];
    const precs2 = [...new Set((state.benchmark?.records || []).map((r) => String(r.precision || '').toLowerCase()).filter(Boolean))];
    const formalFull = modesArr.includes('full') && !modesArr.includes('smoke');
    const formalFp16 = precs2.includes('fp16');
    const acc1 = evaluated >= expected && expected > 0
      ? (formalFull
        ? { cls: 'sb-ok', text: '已达标', desc: `五个模型都已评出精度：${evaluated}/${expected}（正式评测）` }
        : { cls: 'sb-warn', text: '已跑通 · 快速验证', desc: `五个模型都已评出精度：${evaluated}/${expected}。当前是快速验证版成绩（训练轮数少、图片尺寸小）；正式成绩需在显卡上按 50 轮完整训练。` })
      : { cls: 'sb-warn', text: '待实测', desc: `已出精度的模型：${evaluated}/${expected}。需在显卡上完成五个模型的正式训练。` };
    const acc2 = s && s.meets_30fps
      ? ((formalFull && formalFp16)
        ? { cls: 'sb-ok', text: '已达标', desc: `最高加速帧率 ${fmt(s.max_onnx_fps)} FPS ≥ 30 FPS（半精度 FP16 · 预热 20 帧 + 连续测速 100 帧）` }
        : { cls: 'sb-warn', text: '快速验证达标', desc: `${((precs2.join('/') || 'fp32')).toUpperCase()} 精度下最高加速帧率 ${fmt(s.max_onnx_fps)} FPS ≥ 30（预热 20 帧 + 测速 100 帧）；正式的 FP16 成绩待显卡复测。` })
      : (s && s.max_onnx_fps !== null && s.max_onnx_fps !== undefined
        ? { cls: 'sb-warn', text: '未达标', desc: `最高加速帧率 ${fmt(s.max_onnx_fps)} FPS，低于 30；需在显卡上启用半精度复测。` }
        : { cls: 'sb-warn', text: '待实测', desc: '验收线：ONNX 加速后稳定 ≥ 30 帧/秒（预热 20 帧 + 测速 100 帧）' });
    const exportItem = items.find((i) => i.key === 'export_tool');
    const acc3 = exportItem && exportItem.exists
      ? { cls: 'sb-ok', text: '已就绪', desc: `导出与测速工具已就绪，已有 ${s?.total || 0} 条记录可复用` }
      : { cls: 'sb-warn', text: '待补充', desc: '还需补充通用的导出与测速工具' };
    const accs = [
      ['五个模型同条件横评全部跑通', acc1],
      ['ONNX 加速后 ≥ 30 帧/秒', acc2],
      ['导出与测速工具可复用', acc3],
    ];
    $('#acceptanceGrid').innerHTML = accs.map(([title, a]) => `<div class="acc-item"><div class="acc-top"><span class="acc-title">${esc(title)}</span><span class="status-badge ${a.cls}">${esc(a.text)}</span></div><div class="acc-desc">${esc(a.desc)}</div></div>`).join('');

    // 清单
    let list = items;
    if (state.deliveryFilter === 'required') list = list.filter((i) => i.required);
    if (state.deliveryFilter === 'missing') list = list.filter((i) => !i.exists);
    const grid = $('#deliverablesGrid');
    if (!list.length) { grid.innerHTML = '<div class="empty-state"><b>没有符合条件的交付物</b>切换筛选查看其它类别。</div>'; return; }
    grid.innerHTML = list.map((it) => {
      const cls = it.exists ? 'ok' : (it.required ? 'miss' : 'opt');
      const sb = it.exists ? { c: 'sb-ok', t: '已生成' } : (it.required ? { c: 'sb-warn', t: '待补' } : { c: 'sb-pending', t: '可选 · 未生成' });
      return `<div class="deliv-item ${cls}">
        <span class="deliv-cat">${esc(it.category)}${it.required ? ' · 必需' : ''}</span>
        <div class="deliv-top"><div class="deliv-label">${esc(it.label)}</div><span class="status-badge ${sb.c}">${sb.t}</span></div>
        <div class="deliv-path mono">${esc(baseName(it.path))}</div>
        <div class="deliv-meta"><span>${it.exists ? `${esc(it.size_kb)} KB · ${esc(shortTime(it.updated_at))}` : '尚未生成'}</span></div>
      </div>`;
    }).join('');
  }
  function renderReport() {
    const box = $('#reportView');
    const rep = state.report || {};
    const text = rep[state.reportDoc] || '';
    if (!text) {
      box.innerHTML = '<div class="empty-state"><b>这份材料尚未生成</b>稍后刷新即可查看。</div>';
      return;
    }
    box.innerHTML = renderMarkdown(text);
  }
  function renderMarkdown(md) {
    const lines = String(md).replace(/\r\n/g, '\n').split('\n');
    const out = [];
    let i = 0;
    const inline = (raw) => {
      let s = esc(raw);
      const codes = [];
      s = s.replace(/`([^`]+)`/g, (m, c) => { codes.push(c); return `\u0000C${codes.length - 1}\u0000`; });
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
      s = s.replace(/\u0000C(\d+)\u0000/g, (m, idx) => `<code>${codes[Number(idx)]}</code>`);
      return s;
    };
    const isBlockStart = (ln) => /^(#{1,4}\s|```|>\s?|\s*([-*+]|\d+\.)\s+|\s*\|)/.test(ln) || /^(\-{3,}|\*{3,})$/.test(ln.trim()) || ln.trim() === '';
    const splitRow = (ln) => ln.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i += 1; continue; }
      // 代码块
      if (/^```/.test(line.trim())) {
        const lang = line.trim().slice(3).trim();
        const buf = []; i += 1;
        while (i < lines.length && !/^```/.test(lines[i].trim())) { buf.push(lines[i]); i += 1; }
        i += 1;
        out.push(`<pre><code${lang ? ` class="lang-${esc(lang)}"` : ''}>${esc(buf.join('\n'))}</code></pre>`);
        continue;
      }
      // 标题
      const hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) { const n = hm[1].length; out.push(`<h${n}>${inline(hm[2])}</h${n}>`); i += 1; continue; }
      // 分隔线
      if (/^(\-{3,}|\*{3,})$/.test(line.trim())) { out.push('<hr/>'); i += 1; continue; }
      // 引用
      if (/^>\s?/.test(line)) {
        const buf = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, '')); i += 1; }
        out.push(`<blockquote>${inline(buf.join(' '))}</blockquote>`); continue;
      }
      // 表格
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) {
        const head = splitRow(line); i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { rows.push(splitRow(lines[i])); i += 1; }
        out.push(`<table><thead><tr>${head.map((h) => `<th>${inline(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
        continue;
      }
      // 列表
      if (/^\s*([-*+]|\d+\.)\s+/.test(line)) {
        const ordered = /^\s*\d+\.\s+/.test(line);
        const items = [];
        while (i < lines.length && /^\s*([-*+]|\d+\.)\s+/.test(lines[i])) {
          const buf = [lines[i].replace(/^\s*([-*+]|\d+\.)\s+/, '')]; i += 1;
          while (i < lines.length && lines[i].trim() && /^\s{2,}/.test(lines[i]) && !/^\s*([-*+]|\d+\.)\s+/.test(lines[i])) { buf.push(lines[i].trim()); i += 1; }
          items.push(buf.join(' '));
        }
        out.push(ordered ? `<ol>${items.map((t) => `<li>${inline(t)}</li>`).join('')}</ol>` : `<ul>${items.map((t) => `<li>${inline(t)}</li>`).join('')}</ul>`);
        continue;
      }
      // 段落
      const buf = [line];
      i += 1;
      while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) { buf.push(lines[i]); i += 1; }
      out.push(`<p>${buf.map((l) => inline(l)).join('<br/>')}</p>`);
    }
    return out.join('\n');
  }
  async function copyReport() {
    const text = state.report?.[state.reportDoc] || '';
    if (!text) { toast('当前没有可复制的报告内容', 'warn'); return; }
    const ok = await copyText(text);
    flashCopiedBtn($('#btnCopyReport'), ok);
    toast(ok ? '报告全文已复制' : '复制失败', ok ? 'ok' : 'error');
  }

  // ============================================================
  // 事件绑定与启动
  // ============================================================
  function bindEvents() {
    // 主题
    $('#themeToggle').addEventListener('click', toggleTheme);

    // 导航
    $('#navTabs').addEventListener('click', (e) => {
      const btn = e.target.closest('.nav-tab');
      if (btn) switchTab(btn.dataset.tab);
    });
    document.addEventListener('click', (e) => {
      const go = e.target.closest('[data-goto]');
      if (go) switchTab(go.dataset.goto);
    });
    window.addEventListener('hashchange', () => {
      const h = location.hash.replace('#', '');
      if (PANES.includes(h) && h !== state.tab) switchTab(h, { updateHash: false });
    });
    window.addEventListener('resize', () => {
      const active = $('.nav-tab.active');
      if (active) moveIndicator(active);
    });

    // 滚动进度 + 顶栏
    const onScroll = () => {
      const doc = document.documentElement;
      const max = doc.scrollHeight - doc.clientHeight;
      const pct = max > 0 ? Math.min(100, (window.scrollY / max) * 100) : 0;
      $('#scrollProgress').style.width = `${pct}%`;
      $('#topbar').classList.toggle('scrolled', window.scrollY > 8);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    // 卡片 spotlight
    document.addEventListener('pointermove', (e) => {
      const el = e.target.closest ? e.target.closest('.spotlight') : null;
      if (!el) return;
      const r = el.getBoundingClientRect();
      el.style.setProperty('--mx', `${e.clientX - r.left}px`);
      el.style.setProperty('--my', `${e.clientY - r.top}px`);
    }, { passive: true });

    // 波纹
    document.addEventListener('click', (e) => {
      const btn = e.target.closest ? e.target.closest('.btn, .copy-btn, .seg-item') : null;
      if (!btn || btn.disabled) return;
      const r = btn.getBoundingClientRect();
      const size = Math.max(r.width, r.height);
      const span = document.createElement('span');
      span.className = 'ripple';
      span.style.width = span.style.height = `${size}px`;
      span.style.left = `${e.clientX - r.left - size / 2}px`;
      span.style.top = `${e.clientY - r.top - size / 2}px`;
      btn.appendChild(span);
      setTimeout(() => span.remove(), 620);
    });

    // 复制（事件委托）
    document.addEventListener('click', async (e) => {
      const btn = e.target.closest ? e.target.closest('.copy-btn') : null;
      if (!btn || btn.id === 'btnCopyReport') return;
      e.stopPropagation();
      let text = btn.dataset.copyText || '';
      if (!text && btn.dataset.copyTarget) {
        const target = document.getElementById(btn.dataset.copyTarget);
        text = target ? (target.textContent || '') : '';
      }
      if (!text) return;
      const ok = await copyText(text);
      flashCopiedBtn(btn, ok);
      toast(ok ? '已复制到剪贴板' : '复制失败，请手工选择文本', ok ? 'ok' : 'error', 2000);
    });

    // Hero
    $('#heroRunBtn').addEventListener('click', () => switchTab('export'));
    $('#heroRefreshBtn').addEventListener('click', async () => {
      const btn = $('#heroRefreshBtn');
      btn.classList.add('loading');
      const ok = await refreshCore();
      await Promise.allSettled([refreshTasks(), loadOverallLast()]);
      if (state.tab === 'delivery') await refreshReport();
      btn.classList.remove('loading');
      toast(ok ? '实时数据已刷新' : '后端离线，刷新失败', ok ? 'ok' : 'error');
    });

    // 表格筛选 / 排序 / 展开
    $('#tableFilterSeg').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-item');
      if (!b) return;
      state.tableFilter = b.dataset.filter;
      $$('#tableFilterSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      renderTable();
    });
    $('#tableSort').addEventListener('change', (e) => { state.tableSort = e.target.value; renderTable(); });
    const toggleRow = (row) => {
      const key = row.dataset.key;
      state.expandedKey = state.expandedKey === key ? null : key;
      renderTable();
    };
    $('#benchTbody').addEventListener('click', (e) => {
      if (e.target.closest('.copy-btn')) return;
      const row = e.target.closest('tr.row-main');
      if (row) toggleRow(row);
    });
    $('#benchTbody').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const row = e.target.closest('tr.row-main');
      if (row) { e.preventDefault(); toggleRow(row); }
    });
    $('#overviewTbody').addEventListener('click', (e) => {
      const row = e.target.closest('tr.row-main');
      if (!row) return;
      focusModelInTable(row.dataset.model);
    });
    // Hero 模型家族卡片（Model Lineage）：点击跳横评并展开对应模型
    const lineageBox = $('.lineage');
    if (lineageBox) {
      lineageBox.addEventListener('click', (e) => {
        const node = e.target.closest('.lineage-node[data-lineage-model]');
        if (node) focusModelInTable(node.dataset.lineageModel);
      });
    }

    // 帕累托控制
    $('#paretoXSeg').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.paretoX = b.dataset.x;
      $$('#paretoXSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      hideParetoTip(); renderPareto();
    });
    $('#paretoYSeg').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.paretoY = b.dataset.y;
      $$('#paretoYSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      hideParetoTip(); renderPareto();
    });
    $('#btnRefreshPareto').addEventListener('click', () => refreshParetoPng());
    const stageWrap = $('#paretoSvgWrap');
    stageWrap.addEventListener('pointermove', (e) => {
      const g = e.target.closest('.p-point');
      if (!g) { hideParetoTip(); return; }
      showParetoTip(g.dataset.id, e.clientX, e.clientY);
    });
    stageWrap.addEventListener('pointerleave', hideParetoTip);
    stageWrap.addEventListener('focusin', (e) => {
      const g = e.target.closest('.p-point'); if (!g) return;
      const r = g.getBoundingClientRect();
      showParetoTip(g.dataset.id, r.left + r.width / 2, r.top + 4);
    });
    stageWrap.addEventListener('focusout', hideParetoTip);
    stageWrap.addEventListener('click', (e) => {
      const g = e.target.closest('.p-point'); if (!g) return;
      selectPareto(g.dataset.id);
    });
    stageWrap.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const g = e.target.closest('.p-point'); if (!g) return;
      e.preventDefault(); selectPareto(g.dataset.id);
    });

    // 导出面板
    $('#exportForm').addEventListener('submit', submitExport);
    $('#exportForm').addEventListener('input', () => { updateCmdPreview(); });
    $('#weightSelect').addEventListener('change', () => {
      $('#weightHint').textContent = `已找到 ${(state.weights?.items || []).length} 个训练好的模型，当前选择：${modelLabelOf(currentTarget())}。`;
      updateCmdPreview();
    });
    $('#expHalfToggle').addEventListener('click', () => {
      if ($('#expHalfToggle').disabled) return;
      state.export.half = !state.export.half;
      $('#expHalfToggle').setAttribute('aria-checked', String(state.export.half));
      updateCmdPreview();
    });
    $('#expDeliverToggle').addEventListener('click', () => {
      state.export.deliver = !state.export.deliver;
      $('#expDeliverToggle').setAttribute('aria-checked', String(state.export.deliver));
      updateCmdPreview();
    });
    $('#expParetoBtn').addEventListener('click', () => refreshParetoPng());
    $('#taskHistoryList').addEventListener('click', async (e) => {
      const li = e.target.closest('.task-item'); if (!li) return;
      try {
        const r = await api(`/api/tasks/${encodeURIComponent(li.dataset.taskId)}`);
        state.currentTask = r.task;
        renderTerminal(r.task);
        setTaskState(r.task.status);
        if (r.task.status === 'running') followTask(r.task.id);
      } catch (err) { toast(err.message, 'error'); }
    });

    // 整体联调
    $('#btnProbeOverall').addEventListener('click', () => probeOverall(false));
    $('#overallBenchForm').addEventListener('submit', runOverallBench);

    // 交付验收
    $('#deliveryFilterSeg').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.deliveryFilter = b.dataset.cat;
      $$('#deliveryFilterSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      renderDeliveryAll();
    });
    $('#btnRefreshDeliverables').addEventListener('click', async () => { await refreshDeliverables(); toast('交付物清单已重新扫描'); });
    $('#reportSeg').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.reportDoc = b.dataset.doc;
      $$('#reportSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      renderReport();
    });
    $('#btnCopyReport').addEventListener('click', copyReport);
  }

  async function init() {
    initTheme();
    bindEvents();
    const hash = location.hash.replace('#', '');
    if (PANES.includes(hash)) switchTab(hash, { scroll: false, updateHash: false });
    const active = $('.nav-tab.active');
    if (active) requestAnimationFrame(() => moveIndicator(active));
    observeReveals();
    setTaskState('idle');
    await refreshCore();
    await Promise.allSettled([refreshTasks(), loadOverallLast()]);
    if (state.tab === 'delivery') await refreshReport();
    observeReveals();
    window.addEventListener('load', () => { const a = $('.nav-tab.active'); if (a) moveIndicator(a); });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();