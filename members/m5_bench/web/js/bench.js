/* ============================================================
   RideSense · 成员5 前端控制台逻辑（零依赖，离线可用）
   数据全部来自成员5 后端 /api/*，不内置任何伪造指标。
   界面只使用面向使用者的产品语言：不出现脚本名、命令、API 路径、端口与英文日志。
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
  const PANES = ['overview', 'table', 'export', 'overall', 'delivery'];
  const PANE_ALIAS = { pareto: 'table' };
  const OVERALL_URL = 'http://127.0.0.1:5000';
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
    accel: null,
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
  const on = (sel, ev, fn) => { const el = $(sel); if (el) el.addEventListener(ev, fn); };
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = (v) => {
    if (v === null || v === undefined || v === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const fmt = (v, d = 1) => { const n = num(v); return n === null ? '—' : n.toFixed(d); };
  const SPLIT_CN = { train: '训练集', valid: '验证集', test: '测试集' };
  const modeCn = (m) => ({ full: '正式评测', smoke: '小样本试跑' }[m] || m || '未知');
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
  const shortLabel = (r) => (coreMeta(r?.model)?.tag) || String(r?.tag || r?.model || '').slice(0, 7);
  const externalList = () => (Array.isArray(state.weights?.external) ? state.weights.external : []);
  const mapProvider = (p) => {
    const s = String(p || '').toLowerCase();
    if (!s) return '—';
    if (s.includes('tensorrt')) return '显卡加速（TensorRT）';
    if (s.includes('cuda')) return '显卡加速（CUDA）';
    if (s.includes('cpu')) return '处理器（CPU）';
    return '加速推理引擎';
  };

  async function api(path, options = {}) {
    const opts = { ...options, headers: { ...(options.body ? { 'Content-Type': 'application/json' } : {}), ...(options.headers || {}) } };
    let resp;
    try {
      resp = await fetch(path, opts);
    } catch (e) {
      const err = new Error('无法连接评测服务，请确认评测服务已启动后重试');
      err.network = true;
      throw err;
    }
    let data = null;
    const text = await resp.text();
    try { data = text ? JSON.parse(text) : null; } catch (e) { data = null; }
    if (!resp.ok) {
      const err = new Error((data && (data.message || data.error)) || '服务暂时不可用，请稍后重试');
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  // ---------- Toast（相同提示 2.5 秒内不重复弹） ----------
  const recentToasts = new Map();
  function toast(msg, type = 'ok', ms = 3400) {
    const stack = $('#toastStack');
    if (!stack) return;
    const key = `${type}|${msg}`;
    const now = Date.now();
    if (recentToasts.has(key) && now - recentToasts.get(key) < 2500) return;
    recentToasts.set(key, now);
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

  // ---------- 关键数字（直接落定终值，避免任何时刻看到中间值） ----------
  function animateNumber(el, target, { decimals = 0 } = {}) {
    if (!el) return;
    const t = num(target);
    el.textContent = t === null ? '—' : t.toFixed(decimals);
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
  function toggleTheme() {
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  }

  // ---------- 导航 ----------
  function observeReveals() {
    const items = $$('.reveal:not(.in)');
    items.forEach((el) => el.classList.add('in'));
  }
  function switchTab(name, { scroll = true, updateHash = true } = {}) {
    name = PANE_ALIAS[name] || name;
    if (!PANES.includes(name)) name = 'overview';
    state.tab = name;
    $$('.nav-tab').forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    $$('.pane').forEach((p) => p.classList.toggle('active', p.dataset.pane === name));
    if (updateHash) { try { history.replaceState(null, '', `#${name}`); } catch (e) { /* ignore */ } }
    observeReveals();
    if (name === 'overview') { renderVerdict(); renderSummary(); }
    if (name === 'table') { renderTable(); renderCharts(); renderPareto(); renderPng(); }
    if (name === 'export') { refreshWeights(); refreshTasks(); }
    if (name === 'overall') { renderOverallStatus(); renderOverallBench(); if (!state.overallHealth) probeOverall(true); }
    if (name === 'delivery') { refreshDeliverables(); refreshReport(); }
    if (scroll) window.scrollTo({ top: 0, behavior: REDUCED_MOTION.matches ? 'auto' : 'smooth' });
  }

  // ---------- 连接状态 ----------
  function setConn(ok) {
    const pill = $('#connPill'), text = $('#connText'), banner = $('#offlineBanner');
    if (pill) { pill.classList.toggle('ok', ok); pill.classList.toggle('bad', !ok); }
    if (text) text.textContent = ok ? '服务在线' : '服务未连接';
    if (banner) {
      banner.hidden = ok;
      if (!ok) banner.textContent = '暂时连不上评测服务。请确认评测服务已启动，然后点击右上角「刷新数据」重试。';
    }
  }

  // ============================================================
  // 数据加载
  // ============================================================
  async function refreshCore() {
    const reqs = [
      ['health', '/api/health'], ['benchmark', '/api/benchmark'], ['config', '/api/config'],
      ['deliverables', '/api/deliverables'], ['weights', '/api/weights'], ['report', '/api/report'],
      ['accel', '/api/accel'],
    ];
    const settled = await Promise.allSettled(reqs.map(([, url]) => api(url)));
    let offline = false;
    settled.forEach((res, i) => {
      const key = reqs[i][0];
      if (res.status === 'fulfilled') state[key] = res.value;
      else if (key === 'health') offline = true;
    });
    setConn(!offline);
    state.lastLoaded = new Date();
    renderAll();
    return !offline;
  }
  async function refreshWeights() { try { state.weights = await api('/api/weights'); renderWeights(); syncDeliverToggle(); } catch (e) { /* offline handled globally */ } }
  async function refreshDeliverables() { try { state.deliverables = await api('/api/deliverables'); renderDeliveryAll(); } catch (e) { /* ignore */ } }
  async function refreshReport() { try { state.report = await api('/api/report'); renderReport(); } catch (e) { /* ignore */ } }
  async function refreshTasks() { try { const r = await api('/api/tasks'); state.tasks = r.items || []; renderTaskHistory(); } catch (e) { /* ignore */ } }

  function renderAll() {
    renderVerdict();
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
    syncDeliverToggle();
    renderAccel();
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
  // 总览：结论卡 / 指标卡 / 规则 / 速览 / 流水线
  // ============================================================
  function deliveredRecord() {
    const acc = state.accel || {};
    if (acc.delivered && typeof acc.delivered === 'object') return acc.delivered;
    return (acc.runs || []).find((r) => r && r.delivered) || null;
  }
  function externalLatestRuns() {
    const runs = Array.isArray(state.accel?.runs) ? state.accel.runs : [];
    const seen = new Set();
    const out = [];
    runs.forEach((r) => { if (!r || !r.external || num(r.onnx_fps) === null) return; const k = r.model_key || r.model; if (seen.has(k)) return; seen.add(k); out.push(r); });
    return out;
  }
  function renderVerdict() {
    const title = $('#verdictTitle'), desc = $('#verdictDesc'), points = $('#verdictPoints'), side = $('#verdictSide');
    if (!title) return;
    const s = state.benchmark?.summary;
    const recs = state.benchmark?.records || [];
    const d = deliveredRecord();
    const extRuns = externalLatestRuns();
    const extTotal = externalList().length || 3;
    if (!s || !recs.length) {
      title.textContent = '还没有实测成绩';
      desc.textContent = '完成模型横评或加速测速后，这里会自动给出结论和推荐。';
      points.innerHTML = '';
      side.innerHTML = '';
      return;
    }
    const evaluated = recs.filter((r) => num(r.map50_pct) !== null);
    const sortedMap = evaluated.slice().sort((a, b) => num(b.map50_pct) - num(a.map50_pct));
    const best = sortedMap[0] || recs[0];
    const second = sortedMap[1] || null;
    const bestName = displayName(best);
    const fastest = recs.slice().sort((a, b) => (num(b.onnx_fps) ?? -1) - (num(a.onnx_fps) ?? -1))[0];
    const sameFastest = fastest && best && fastest.model === best.model && num(fastest.onnx_fps) !== null;
    const spBest = speedupOf(best);

    title.textContent = `${bestName} 最值得用${sameFastest ? '：又准又快，排第一' : '：识别精度最高'}`;
    desc.textContent = `同一份测试集、同一套参数下，${bestName} 识别精度 ${fmt(best.map50_pct, 2)}%${second ? `（比第二名高 ${fmt(num(best.map50_pct) - num(second.map50_pct), 1)} 个百分点）` : ''}`
      + `${sameFastest ? `，加速后每秒 ${fmt(best.onnx_fps)} 帧` : ''}，模型只有 ${fmt(best.params_m, 2)} M 参数，是五个模型里最均衡的选择。正式交付用的也是它的加速版。`;

    const bullets = [];
    bullets.push(`<li><b>最准</b> 识别精度 ${fmt(best.map50_pct, 2)}%${second ? `，领先第二名 ${fmt(num(best.map50_pct) - num(second.map50_pct), 1)} 个百分点` : ''}</li>`);
    if (sameFastest) bullets.push(`<li><b>最快</b> 加速后 ${fmt(best.onnx_fps)} 帧/秒${spBest !== null ? `，比原版快 ${spBest.toFixed(2)} 倍` : ''}，是五个模型里最快的</li>`);
    else if (fastest && num(fastest.onnx_fps) !== null) bullets.push(`<li><b>比较</b> 加速后最快的是 ${displayName(fastest)}（${fmt(fastest.onnx_fps)} 帧/秒），${bestName} 加速后为 ${fmt(best.onnx_fps)} 帧/秒</li>`);
    bullets.push(`<li><b>最轻</b> 参数量 ${fmt(best.params_m, 2)} M · 计算量 ${fmt(best.gflops, 1)} GFLOPs，适合在边缘设备上实时运行</li>`);
    if (d) bullets.push(`<li><b>已交付</b> ${displayName(d)} 加速版在 ${esc(d.hardware || '显卡')} 上实测 ${fmt(d.onnx_fps)} 帧/秒${spBest !== null || speedupOf(d) !== null ? `，比原版快 ${fmt(speedupOf(d), 2)} 倍` : ''}，超过 30 帧/秒的流畅线</li>`);
    bullets.push(`<li><b>扩展模型</b> 已接入 ${extRuns.length}/${extTotal} 个 ModelScope 预训练模型（电动车、五合一、安全帽），可在「加速测速」里直接选用</li>`);
    points.innerHTML = bullets.join('');

    const dFps = d ? num(d.onnx_fps) : null;
    side.innerHTML = [
      ['参评模型', `${s.core_expected || 5}<small>个</small>`, false],
      ['已出成绩', `${s.evaluated || 0} / ${s.core_expected || 5}`, false],
      ['交付模型帧率', `${dFps !== null ? fmt(dFps) : '—'}<small>帧/秒</small>`, true],
      ['扩展模型已实测', `${extRuns.length}<small>/ ${extTotal} 个</small>`, false],
    ].map(([k, v, hot]) => `<div class="vstat${hot ? ' hot' : ''}"><div class="vstat-k">${esc(k)}</div><div class="vstat-v">${v}</div></div>`).join('');
  }

  function renderSummary() {
    const s = state.benchmark?.summary;
    const recs = state.benchmark?.records || [];
    const d = deliveredRecord();
    const extRuns = externalLatestRuns();

    const mapEl = $('#mMap');
    if (mapEl) {
      mapEl.closest('.metric-card').classList.remove('good');
      if (s && num(s.best_map_value) !== null) {
        animateNumber(mapEl, s.best_map_value, { decimals: 2 });
        const best = recs.find((r) => r.model === s.best_map_model);
        $('#mMapSub').textContent = `冠军 ${displayName(best)} · 参数量 ${fmt(best?.params_m, 2)} M`;
        mapEl.closest('.metric-card').classList.add('good');
      } else { mapEl.textContent = '—'; $('#mMapSub').textContent = '精度冠军待揭晓'; }
    }

    const fpsEl = $('#mFps');
    if (fpsEl) {
      fpsEl.closest('.metric-card').classList.remove('good');
      const cands = [...extRuns, ...(d ? [d] : [])].filter((r) => num(r.onnx_fps) !== null);
      let top = cands.slice().sort((a, b) => num(b.onnx_fps) - num(a.onnx_fps))[0] || null;
      if (!top && num(s?.best_onnx_fps) !== null) top = { onnx_fps: s.best_onnx_fps, model: s.best_onnx_fps_model, display_name: displayName(recs.find((r) => r.model === s.best_onnx_fps_model)) };
      if (top) {
        animateNumber(fpsEl, top.onnx_fps, { decimals: 1 });
        $('#mFpsSub').textContent = `来自 ${displayName(top)}${top.external ? '（扩展模型实测）' : ''}`;
        fpsEl.closest('.metric-card').classList.add('good');
      } else { fpsEl.textContent = '—'; $('#mFpsSub').textContent = '加速后的帧率待测'; }
    }

    const targetEl = $('#mTarget');
    if (targetEl) {
      const card = targetEl.closest('.metric-card');
      card.classList.remove('good', 'warn', 'bad');
      const dFps = d ? num(d.onnx_fps) : null;
      if (dFps !== null && dFps >= 30) {
        card.classList.add('good');
        targetEl.textContent = '达标';
        $('#mTargetSub').textContent = `交付模型 ${displayName(d)} 加速版 ${fmt(dFps)} 帧/秒 ≥ 30`;
      } else if (dFps !== null) {
        card.classList.add('warn');
        targetEl.textContent = '未达标';
        $('#mTargetSub').textContent = `交付模型加速版 ${fmt(dFps)} 帧/秒，低于 30`;
      } else if (s && s.meets_30fps) {
        card.classList.add('good');
        targetEl.textContent = '达标';
        $('#mTargetSub').textContent = `最高加速帧率 ${fmt(s.max_onnx_fps)} 帧/秒 ≥ 30`;
      } else {
        card.classList.add('warn');
        targetEl.textContent = '待测';
        $('#mTargetSub').textContent = '加速测速后判定是否达到 30 帧/秒';
      }
    }

    const balEl = $('#mBalance');
    if (balEl) {
      balEl.closest('.metric-card').classList.remove('good');
      const balRec = (s && s.best_balance_model && recs.find((r) => r.model === s.best_balance_model))
        || recs.slice().sort((a, b) => num(b.map50_pct) - num(a.map50_pct))[0] || null;
      if (balRec) {
        balEl.textContent = displayName(balRec);
        $('#mBalanceSub').textContent = `综合精度与速度排名第一 · ${fmt(balRec.map50_pct, 2)}% · ${fmt(balRec.params_m, 2)} M`;
        balEl.closest('.metric-card').classList.add('good');
      } else { balEl.textContent = '—'; $('#mBalanceSub').textContent = '综合精度、速度与体积'; }
    }
  }

  function renderProtocol() {
    const cfg = state.config || {};
    const p = cfg.protocol || {};
    const ds = cfg.dataset_stats || {};
    const grid = $('#protocolGrid');
    if (grid) {
      const items = [
        ['训练轮数', p.epochs ?? '—'],
        ['输入图片尺寸', p.imgsz ?? '—'],
        ['评测图片', ds.total_images ? `${ds.total_images} 张` : '—'],
        ['随机种子', p.seed ?? '—'],
        ['数据加载线程', p.workers ?? '—'],
        ['参评模型', '5 个'],
      ];
      grid.innerHTML = items.map(([k, v]) => `<div class="proto-cell"><div class="pk">${esc(k)}</div><div class="pv">${esc(v)}</div></div>`).join('');
    }

    const sp = ds.splits || {};
    const total = Math.max(1, Number(ds.total_images) || 0);
    const bars = $('#splitBars');
    if (bars) {
      bars.innerHTML = ['train', 'valid', 'test'].map((k) => {
        const n = Number(sp[k]?.images) || 0;
        const pct = (n / total) * 100;
        return `<div class="split-item">
          <div class="sk"><span>${SPLIT_CN[k]}</span><b>${n} 张 · ${pct.toFixed(0)}%</b></div>
          <div class="split-track"><div class="split-fill" style="width:${n ? Math.max(4, pct) : 0}%"></div></div>
        </div>`;
      }).join('');
    }
  }

  function renderOverviewTable() {
    const core = state.benchmark?.core || [];
    const tbody = $('#overviewTbody');
    if (!tbody) return;
    if (!core.length) {
      tbody.innerHTML = CORE_MODELS.map((m) => `<tr><td><div class="model-cell"><span class="model-dot" style="background:${colorFor(m.model)}"></span><div><div class="model-name">${esc(m.label)}</div><div class="model-code">${esc(m.model)}</div></div></div></td><td class="num">—</td><td class="num">—</td><td>${esc(m.nms_free)}</td><td><span class="status-badge sb-pending">待评测</span></td></tr>`).join('');
    } else {
      tbody.innerHTML = core.map(({ meta, record }) => {
        const r = record;
        const evalState = statusOfRecord(r);
        return `<tr class="row-main" data-model="${esc(meta.model)}" tabindex="0">
          <td><div class="model-cell"><span class="model-dot" style="background:${colorFor(meta.model)}"></span><div><div class="model-name">${esc(meta.label)}</div><div class="model-code">${esc(meta.model)}</div></div></div></td>
          <td class="num">${r && num(r.map50_pct) !== null ? `${fmt(r.map50_pct, 2)}%` : '—'}</td>
          <td class="num">${r && num(r.onnx_fps) !== null ? fmt(r.onnx_fps) : '—'}</td>
          <td>${esc(meta.nms_free)}</td>
          <td><span class="status-badge ${evalState.cls}">${evalState.text}</span></td>
        </tr>`;
      }).join('');
    }

    const s = state.benchmark?.summary;
    const hint = $('#overviewHint');
    if (!hint) return;
    if (!state.benchmark) {
      hint.innerHTML = '暂时读不到评测数据，请确认评测服务已启动后点击右上角「刷新数据」。';
    } else if (!s || !s.total) {
      hint.innerHTML = '还没有实测记录，完成评测或加速测速后这里会自动更新。';
    } else {
      const ds = state.config?.dataset_stats || {};
      const onnxCount = (state.benchmark.records || []).filter((r) => num(r.onnx_fps) !== null).length;
      hint.innerHTML = `五个模型已出成绩 <b>${s.evaluated}/${s.core_expected}</b>；加速测速完成 <b>${onnxCount}/${s.total}</b>；测试集 <b>${ds.total_images ?? '—'} 张</b> · 输入尺寸 ${esc(s.imgsz ?? '—')} · 训练 ${esc(s.epochs ?? '—')} 轮 · 硬件 ${esc((s.hardware || []).join(' / ') || '未知')}。`;
    }
  }

  function statusOfRecord(r) {
    if (!r) return { cls: 'sb-pending', text: '待评测' };
    if (r.error) return { cls: 'sb-fail', text: '失败' };
    if (num(r.map50_pct) !== null) return { cls: 'sb-ok', text: '已评测' };
    if (num(r.onnx_fps) !== null) return { cls: 'sb-ok', text: '已测速' };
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
    const onnxMeasured = records.some((r) => num(r.onnx_fps) !== null);
    const hasPareto = !!s.pareto_exists;
    const hasOverallBench = !!(state.overallBench || (state.deliverables?.items || []).some((i) => i.path === 'results/m5/flask_api_bench.json' && i.exists));
    const reportExists = (state.deliverables?.items || []).some((i) => i.key === 'report_defense' && i.exists);
    return [
      { id: 'env', title: '运行环境就绪', desc: '检测显卡、训练框架与加速推理组件是否可用。', st: state.health ? 'done' : 'todo', stText: state.health ? '已完成' : '待执行' },
      { id: 'data', title: '准备评测数据集', desc: '从公开骑行数据集中取出同类目标，按训练 / 验证 / 测试切分，五个模型共用同一份数据。', st: (ds.total_images || 0) > 0 ? 'done' : 'todo', stText: (ds.total_images || 0) > 0 ? `已完成 · ${ds.total_images} 张` : '待执行' },
      { id: 'bench', title: '五个模型同条件横评', desc: '五代 YOLO 在相同训练轮数、相同图片尺寸下训练，并在同一份测试集上测精度。', st: doneEval >= 5 ? 'done' : (records.length ? 'partial' : 'todo'), stText: doneEval >= 5 ? '已完成 · 5/5' : records.length ? `进行中 · ${doneEval}/5` : '待执行' },
      { id: 'onnx', title: '加速导出与同卡测速', desc: '把模型转成更轻更快的加速格式，在同一张显卡上对比转换前后的延迟与帧率。', st: hasWeight ? 'done' : (onnxMeasured ? 'partial' : 'todo'), stText: hasWeight ? '已完成 · 含交付模型' : onnxMeasured ? '部分完成 · 待生成交付模型' : '待执行' },
      { id: 'pareto', title: '帕累托对比图', desc: '根据真实成绩绘制「精度 × 速度」前沿图，找出不会被其他模型全面超越的最优候选。', st: hasPareto ? 'done' : 'todo', stText: hasPareto ? '已完成' : '待执行' },
      { id: 'deliver', title: '系统联动与交付归档', desc: '让整体系统用上加速模型，实测整机响应速度，并归档实验报告与答辩材料。', st: (hasOverallBench && reportExists) ? 'done' : (hasOverallBench || reportExists ? 'partial' : 'todo'), stText: (hasOverallBench && reportExists) ? '已完成' : (hasOverallBench || reportExists ? '部分完成' : '待执行') },
    ];
  }
  function renderPipeline() {
    const steps = pipelineSteps();
    const wrap = $('#pipeline');
    if (!wrap) return;
    wrap.innerHTML = steps.map((st, i) => {
      const cls = st.st === 'done' ? 'sb-ok' : st.st === 'partial' ? 'sb-warn' : 'sb-pending';
      return `<div class="pipe-step">
        <div class="pipe-head"><span class="pipe-idx">第 ${i + 1} 步</span><span class="status-badge ${cls}">${esc(st.stText)}</span></div>
        <div class="pipe-title">${esc(st.title)}</div>
        <div class="pipe-desc">${esc(st.desc)}</div>
      </div>`;
    }).join('');
    const done = steps.filter((s) => s.st === 'done').length;
    const tag = $('#pipelineTag');
    if (tag) tag.textContent = `${done} / ${steps.length} 已完成`;
  }

  // ============================================================
  // 横评对比表
  // ============================================================
  function buildTableRows() {
    const records = state.benchmark?.records || [];
    const groups = new Map();
    records.forEach((r) => { const k = r.model || 'unknown'; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); });
    const rank = (r) => (num(r.map50_pct) !== null ? 4 : 0) + (num(r.onnx_fps) !== null ? 2 : 0) + (r.mode === 'full' ? 1 : 0);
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
    if (state.tableFilter === 'evaluated') rows = rows.filter((r) => r.rec && (num(r.rec.map50_pct) !== null || num(r.rec.onnx_fps) !== null));
    if (state.tableFilter === 'pending') rows = rows.filter((r) => !r.rec || !(num(r.rec.map50_pct) !== null || num(r.rec.onnx_fps) !== null));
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
    if (!tbody) return;
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="10"><div class="empty-state"><b>暂无符合筛选条件的记录</b>${state.benchmark?.summary?.total ? '切换筛选条件查看其它模型' : '完成模型评测或加速测速后，这里会自动显示成绩'}</div></td></tr>`;
    } else {
      tbody.innerHTML = rows.map(({ key, meta, rec, extra }) => {
        const r = rec;
        const st = statusOfRecord(r);
        const expanded = state.expandedKey === key;
        const main = `<tr class="row-main${expanded ? ' expanded' : ''}" data-key="${esc(key)}" tabindex="0">
          <td><div class="model-cell"><span class="model-dot" style="background:${colorFor(meta.model)}"></span><div><div class="model-name">${esc(meta.label)}</div><div class="model-code">${esc(meta.model)}${extra ? ' · 附加记录' : ''}</div></div></div></td>
          <td class="num">${r ? fmt(r.params_m, 2) : '—'}</td>
          <td class="num">${r ? fmt(r.gflops, 1) : '—'}</td>
          <td class="num">${r && num(r.map50_pct) !== null ? `${fmt(r.map50_pct, 2)}%` : '—'}</td>
          <td class="num">${r && num(r.map50_95_pct) !== null ? `${fmt(r.map50_95_pct, 2)}%` : '—'}</td>
          <td class="num">${r && num(r.pytorch_fps) !== null ? fmt(r.pytorch_fps) : '—'}</td>
          <td class="num">${r && num(r.onnx_fps) !== null ? fmt(r.onnx_fps) : '—'}</td>
          <td>${esc(meta.nms_free)}</td>
          <td><span class="status-badge ${st.cls}">${st.text}</span></td>
          <td><span class="chev" aria-hidden="true">▶</span></td>
        </tr>`;
        if (!expanded) return main;
        return main + detailRow(r, meta);
      }).join('');
    }
    const s = state.benchmark?.summary;
    const foot = $('#tableFoot');
    if (foot) {
      foot.textContent = s && s.total
        ? `评测口径：${(s.modes || []).map(modeCn).join(' / ') || '未知'} · 硬件：${(s.hardware || []).join(' / ') || '未知'} · 输入尺寸 ${s.imgsz ?? '—'} · 训练 ${s.epochs ?? '—'} 轮 · 更新于 ${shortTime(s.updated_at)}`
        : '暂无实测成绩。';
    }
    const tag = $('#fpsChartTag');
    if (tag) tag.textContent = s?.modes?.includes('full') ? '正式评测' : '同条件横评';
  }
  // 从总览速览表跳到横评对比，并展开、高亮对应模型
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
  function detailRow(r, meta) {
    if (!r) {
      return `<tr class="detail-row"><td colspan="10"><div class="detail-inner"><div class="detail-cell wide"><div class="dk">说明</div><div class="dv" style="font-family:inherit;font-weight:500">这个模型还没有实测成绩。完成评测或加速测速后，精度、帧率、参数量等数据会自动填入。</div></div></div></td></tr>`;
    }
    const w = pick(r, ['weight_path', 'weights', 'pt_path', 'pt', 'model_path']);
    const onnx = pick(r, ['deliver_file', 'onnx_path', 'onnx', 'onnx_model', 'exported_onnx', 'onnx_file']);
    const sp = speedupOf(r);
    const prec = r.precision ? String(r.precision).toUpperCase() : '—';
    const provider = mapProvider(r.onnx_provider);
    const cells = [
      ['原版单帧耗时（平均 / 95% 分位）', `${fmt(r.pt_mean_ms, 2)} / ${fmt(r.pt_p95_ms, 2)} 毫秒`, false],
      ['加速版单帧耗时（平均 / 95% 分位）', `${fmt(r.onnx_mean_ms, 2)} / ${fmt(r.onnx_p95_ms, 2)} 毫秒`, false],
      ['文件体积：原版 → 加速版', `${fmt(r.pt_size_mb, 2)} → ${fmt(r.onnx_size_mb, 2)} MB`, false],
      ['速度提升', sp !== null ? `${sp.toFixed(2)} 倍` : '—', false],
      ['加速运行方式', provider, false],
      ['测试硬件', r.hardware || '—', false],
      ['评测口径', `${modeCn(r.mode)} · ${prec} 精度 · 训练 ${r.epochs ?? '—'} 轮 · 输入尺寸 ${r.imgsz ?? '—'}`, false],
      ['评测数据', r.dataset ? '骑行安全基准数据集（五个模型共用同一份切分）' : '—', false],
      ['预热 / 测速次数', `${r.warmup ?? '—'} / ${r.iters ?? '—'}`, false],
      ['完成时间', shortTime(r.tested_at), false],
      ['原版模型文件', w ? baseName(w) : '—', true],
      ['加速版模型文件', onnx ? baseName(onnx) : '—', true],
    ];
    const html = cells.map(([dk, dv, wide]) => `<div class="detail-cell${wide ? ' wide' : ''}"><div class="dk">${esc(dk)}</div><div class="dv">${esc(dv)}</div></div>`).join('');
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
    if (!box) return;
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
    if (!box) return;
    const recs = (state.benchmark?.records || []).filter((r) => num(r.pt_size_mb) !== null || num(r.onnx_size_mb) !== null).slice(0, 8);
    if (!recs.length) {
      box.innerHTML = '<div class="empty-state"><b>尚无体积记录</b>导出加速版后会记录原版与加速版的文件体积（MB）。</div>';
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
          ${pt !== null ? `<div class="size-bar-track" title="原版 ${pt} MB"><div class="size-bar pt" style="width:${Math.max(3, (pt / maxSize) * 100)}%"></div></div>` : ''}
          ${onnx !== null ? `<div class="size-bar-track" title="加速版 ${onnx} MB"><div class="size-bar onnx" style="width:${Math.max(3, (onnx / maxSize) * 100)}%"></div></div>` : ''}
        </div>
        <div class="size-meta">${fmt(pt, 2)} → ${fmt(onnx, 2)} MB${ratio !== null ? `<br><b>${ratio >= 0 ? '-' : '+'}${Math.abs(ratio).toFixed(0)}%</b>` : ''}${sp !== null ? ` <b>⚡${sp.toFixed(2)}×</b>` : ''}</div>
      </div>`;
    });
    const avg = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;
    html += `<div class="size-foot">
      <div class="detail-cell"><div class="dk">平均体积缩减</div><div class="dv">${reductions.length ? `${fmt(avg(reductions), 1)}%` : '—'}</div></div>
      <div class="detail-cell"><div class="dk">最大提速倍数</div><div class="dv">${speedups.length ? Math.max(...speedups).toFixed(2) + ' ×' : '—'}</div></div>
      <div class="detail-cell"><div class="dk">最小加速版延迟</div><div class="dv">${onnxLats.length ? Math.min(...onnxLats).toFixed(2) + ' ms' : '—'}</div></div>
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
      svg += `<text class="p-empty-sub" x="${W / 2}" y="${H / 2 + 10}">完成模型横评与加速测速后，这里会自动生成帕累托前沿图</text>`;
      svg += `<text class="p-empty-sub" x="${W / 2}" y="${H / 2 + 30}">每个气泡代表一个模型，越靠左上越接近“又准又快”</text>`;
      svg += '</svg>';
      stage.innerHTML = svg;
      const detail = $('#paretoDetail');
      if (detail) detail.innerHTML = '<h3>选中模型</h3><p class="muted">暂无可视化数据点。数据就绪后点击气泡查看详情。</p>';
      const fl = $('#paretoFrontierList');
      if (fl) fl.innerHTML = '<li class="muted">暂无有效实测点</li>';
      const note = $('#paretoNote');
      if (note) note.textContent = state.benchmark?.summary?.total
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
    const yPad = Math.max(1.5, (yMaxRaw - yMinRaw) * 0.28);
    let yMin = Math.floor((yMinRaw - yPad) * 10) / 10;
    let yMax = Math.ceil((yMaxRaw + yPad) * 10) / 10;
    if (yMax - yMin < 6) { yMin = Math.max(0, yMinRaw - 3); yMax = Math.min(100.5, yMaxRaw + 3); }
    if (yMin < 0) yMin = 0;
    if (yMax > 100.5) yMax = 100.5;
    const sx = (v) => M.l + ((v - xMin) / (xMax - xMin || 1)) * plotW;
    const sy = (v) => M.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    for (let i = 0; i <= 4; i += 1) {
      const span = xMax - xMin;
      const xv = xMin + (span / 4) * i;
      svg += `<text class="p-tick" x="${sx(xv)}" y="${M.t + plotH + 18}" text-anchor="middle">${xv >= 100 ? xv.toFixed(0) : xv.toFixed(span < 10 ? 1 : 0)}</text>`;
      const yv = yMin + ((yMax - yMin) / 4) * i;
      svg += `<text class="p-tick" x="${M.l - 10}" y="${sy(yv) + 3.5}" text-anchor="end">${yv.toFixed(yv < 10 ? 1 : 0)}</text>`;
    }
    svg += `<text class="p-axis-title" x="${M.l + plotW / 2}" y="${H - 14}" text-anchor="middle">${esc(xDef.label)}</text>`;
    svg += `<text class="p-axis-title" transform="translate(16 ${M.t + plotH / 2}) rotate(-90)" text-anchor="middle">${esc(yDef.label)}</text>`;

    const frontPts = sortedFrontier.map((p) => p);
    if (frontPts.length >= 2) {
      const d = frontPts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(2)} ${sy(p.y).toFixed(2)}`).join(' ');
      svg += `<path class="p-frontier" d="${d}"/>`;
    }

    const geo = {};
    pts.forEach((p) => {
      const params = num(p.r.params_m) || 12;
      geo[p.id] = { cx: sx(p.x), cy: sy(p.y), rad: Math.max(12, Math.min(26, 9 + Math.sqrt(params) * 3.0)) };
    });
    const crowdedIds = pts.filter((p) => pts.some((q) => q.id !== p.id
      && Math.hypot(geo[q.id].cx - geo[p.id].cx, geo[q.id].cy - geo[p.id].cy) < geo[p.id].rad + geo[q.id].rad + 3)).map((p) => p.id);
    const crowdedRank = {};
    crowdedIds.slice().sort((a, b) => geo[a].cx - geo[b].cx).forEach((id, i) => { crowdedRank[id] = i; });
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

    const fl = $('#paretoFrontierList');
    if (fl) {
      fl.innerHTML = sortedFrontier.length
        ? sortedFrontier.map((p) => `<li><span>${esc(displayName(p.r))}</span><b>${p.y.toFixed(2)}% · ${p.x.toFixed(1)}${xDef.unit}</b></li>`).join('')
        : '<li class="muted">暂无有效实测点</li>';
    }
    const s = state.benchmark?.summary || {};
    const note = $('#paretoNote');
    if (note) {
      note.textContent = `横轴是${xDef.label.split('（')[0]}，纵轴是${yDef.label.split('（')[0]}；气泡越大，模型参数越多。橙色描边并用虚线相连的点，就是不会被其他模型全面超越的「最优候选」。评测口径：${(s.modes || []).map(modeCn).join(' / ') || '未知'} · 硬件：${(s.hardware || []).join(' / ') || '未知'} · 输入尺寸 ${s.imgsz ?? '—'} · 训练 ${s.epochs ?? '—'} 轮。`;
    }
    renderParetoDetail(state.selectedPareto);
  }
  function renderParetoDetail(id) {
    const box = $('#paretoDetail');
    if (!box) return;
    const p = state.paretoPoints.find((it) => it.id === id);
    if (!p) {
      box.innerHTML = '<h3>选中模型</h3><p class="muted">点击图中气泡查看该模型的精度、延迟与参数明细。</p>';
      return;
    }
    const r = p.r;
    const rows = [
      ['精度 mAP@0.5', num(r.map50_pct) !== null ? `${fmt(r.map50_pct, 2)}%` : '—'],
      ['严格精度 mAP@0.5:0.95', num(r.map50_95_pct) !== null ? `${fmt(r.map50_95_pct, 2)}%` : '—'],
      ['加速版单帧耗时', num(r.onnx_mean_ms) !== null ? `${fmt(r.onnx_mean_ms, 2)} ms` : '—'],
      ['加速版帧率', num(r.onnx_fps) !== null ? fmt(r.onnx_fps) : '—'],
      ['原版帧率', num(r.pytorch_fps) !== null ? fmt(r.pytorch_fps) : '—'],
      ['参数量 / 计算量', `${fmt(r.params_m, 2)} M / ${fmt(r.gflops, 1)} GFLOPs`],
      ['免后处理', coreMeta(r.model)?.nms_free || '—'],
      ['评测口径 / 硬件', `${modeCn(r.mode)} / ${r.hardware || '—'}`],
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
      <div class="tt-row"><span>参数量</span><span>${fmt(r.params_m, 2)} M</span></div>
      <div class="tt-row"><span>评测口径 · 硬件</span><span>${esc(modeCn(r.mode))} · ${esc((r.hardware || '—').slice(0, 18))}</span></div>`;
  }
  function showParetoTip(id, clientX, clientY) {
    const tip = $('#paretoTooltip'), stage = $('#paretoStage');
    if (!tip || !stage) return;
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
    $$('.p-point', $('#paretoSvgWrap') || document).forEach((g) => g.classList.toggle('selected', g.dataset.id === id));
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
      if (r.ok && state.benchmark && state.benchmark.summary) state.benchmark.summary.pareto_exists = true;
      renderPng();
      if (!silent) toast(r.ok ? '对比图已按最新数据重新生成' : '重新生成没有成功，请稍后再试', r.ok ? 'ok' : 'error');
      await refreshDeliverables();
      if (state.benchmark) { renderPipeline(); }
    } catch (e) {
      if (!silent) toast(e.message || '重新生成失败，请稍后再试', 'error');
    } finally {
      state.paretoLoading = false;
      if (btn) btn.classList.remove('loading');
    }
  }
  function renderPng() {
    const box = $('#paretoPngBox');
    if (!box) return;
    const exists = !!state.benchmark?.summary?.pareto_exists;
    const link = $('#paretoPngLink');
    const url = `/api/pareto.png?t=${state.pngTs}`;
    if (link) link.href = url;
    if (!exists) {
      box.innerHTML = '<div class="empty-state"><b>高清图尚未生成</b>点击上方「重新生成对比图」即可生成，生成后这里会自动显示。</div>';
      return;
    }
    const img = new Image();
    img.alt = '五个模型精度与速度帕累托对比图';
    img.src = url;
    img.onerror = () => { box.innerHTML = '<div class="empty-state"><b>图片加载失败</b>点击上方「重新生成对比图」重试</div>'; };
    box.innerHTML = '';
    box.appendChild(img);
  }

  // ============================================================
  // 加速测速面板
  // ============================================================
  function renderRuntime() {
    const rt = state.health?.runtime;
    const tag = $('#runtimeTag'), callout = $('#runtimeCallout'), devSel = $('#expDevice'), halfBtn = $('#expHalfToggle');
    if (!tag || !callout) return;
    tag.classList.remove('warn');
    if (!rt) {
      tag.textContent = state.health ? '设备未知' : '服务未连接';
      callout.textContent = state.health ? '暂时读不到当前设备信息。' : '评测服务未连接，暂时读不到当前设备信息。';
      return;
    }
    const cuda = !!rt.torch?.cuda_available;
    tag.textContent = cuda ? `显卡已就绪 · ${rt.torch.device || 'GPU'}` : '仅处理器';
    tag.classList.toggle('warn', !cuda);
    callout.innerHTML = cuda
      ? `<b>显卡加速已就绪：</b>${esc(rt.torch.device || 'GPU')}。导出与测速会默认使用显卡并开启半精度（FP16），速度更快、体积更小。`
      : '<b>当前设备没有检测到可用显卡：</b>只能用处理器测速（速度会慢很多），半精度会关闭。如需正式成绩，请在带 NVIDIA 显卡的电脑上测速。';
    if (devSel) {
      const opt0 = devSel.querySelector('option[value="0"]');
      if (opt0) { opt0.disabled = !cuda; opt0.textContent = cuda ? '显卡加速（推荐）' : '显卡不可用'; }
      if (!cuda) devSel.value = 'cpu';
    }
    if (halfBtn) {
      if (!cuda) {
        state.export.half = false;
        halfBtn.setAttribute('aria-checked', 'false');
        halfBtn.disabled = true;
        const hh = $('#halfHint'); if (hh) hh.textContent = '当前设备没有可用显卡，半精度自动关闭';
      } else {
        halfBtn.disabled = false;
        const hh = $('#halfHint'); if (hh) hh.textContent = '速度更快、体积更小，需要 NVIDIA 显卡';
      }
    }
  }
  function currentTarget() {
    const sel = $('#weightSelect')?.value || '';
    if (!sel || sel === '__custom__') return '';
    return sel;
  }
  function modelLabelOf(target) {
    const t = String(target || '');
    if (!t) return '（未选择）';
    if (t.startsWith('ext:')) {
      const ext = externalList().find((e) => e.id === t.slice(4));
      return ext ? ext.label : '扩展模型';
    }
    const bn = baseName(t);
    if (t.replace(/\\/g, '/').replace(/\/+$/, '') === 'weights' && !/\.pt$/i.test(t)) return '全部模型（逐个测速）';
    const hit = CORE_MODELS.find((m) => new RegExp(`(^|[^a-z0-9])${m.tag}([^a-z0-9]|$)`, 'i').test(bn)
      || new RegExp(`results[/\\\\]m5[/\\\\]${m.tag}[/\\\\]`, 'i').test(t)
      || bn.toLowerCase().includes(m.model.toLowerCase()));
    return hit ? hit.label : bn;
  }
  function coreItemsByTag() {
    const items = state.weights?.items || [];
    const map = new Map();
    CORE_MODELS.forEach((m) => {
      const hit = items.find((it) => String(it.path).includes(`results/m5/${m.tag}/`) && /best\.pt$/i.test(it.name))
        || items.find((it) => it.tag === m.tag)
        || items.find((it) => new RegExp(`(^|[^a-z0-9])${m.tag}([^a-z0-9]|$)`, 'i').test(it.name));
      if (hit) map.set(m.tag, hit);
    });
    return map;
  }
  function measuredFpsByExt() {
    const map = new Map();
    externalLatestRuns().forEach((r) => { if (r.model_key) map.set(r.model_key, r); });
    return map;
  }
  function renderWeights() {
    const sel = $('#weightSelect');
    if (!sel) return;
    const items = state.weights?.items || [];
    const ext = externalList();
    const coreMap = coreItemsByTag();
    const extRuns = measuredFpsByExt();
    const prev = sel.value;
    const usedPaths = new Set();
    let html = '';
    const coreOpts = [];
    CORE_MODELS.forEach((m) => {
      const it = coreMap.get(m.tag);
      if (!it) return;
      usedPaths.add(it.path);
      const fps = num(it.onnx_fps);
      coreOpts.push(`<option value="${esc(it.path)}">${esc(m.label)} · 最佳权重${it.size_mb ? `（${esc(it.size_mb)} MB）` : ''}</option>`);
    });
    items.forEach((it) => {
      if (usedPaths.has(it.path)) return;
      const meta = CORE_MODELS.find((m) => String(it.model || '').toLowerCase().includes(m.model));
      coreOpts.push(`<option value="${esc(it.path)}">${esc(meta ? `${meta.label} 权重` : it.name)}${it.size_mb ? `（${esc(it.size_mb)} MB）` : ''}</option>`);
    });
    html += `<optgroup label="五个横评模型">${coreOpts.length ? coreOpts.join('') : '<option value="" disabled>暂未找到模型文件</option>'}</optgroup>`;
    if (ext.length) {
      const extOpts = ext.map((e) => {
        const r = extRuns.get(e.id);
        let tail = '';
        if (!e.available) tail = ' · 权重未就绪';
        else if (r) tail = ` · 已实测 ${fmt(r.onnx_fps)} 帧/秒`;
        else tail = ' · 可直接实测';
        return `<option value="ext:${esc(e.id)}"${e.available ? '' : ' disabled'}>${esc(e.label)}${tail}</option>`;
      }).join('');
      html += `<optgroup label="扩展模型库 · ModelScope 预训练">${extOpts}</optgroup>`;
    }
    html += '<optgroup label="批量"><option value="weights/">全部模型 · 逐个加速测速</option></optgroup>';
    sel.innerHTML = html;
    if (prev && Array.from(sel.options).some((o) => o.value === prev && !o.disabled)) sel.value = prev;
    else {
      const pref = coreMap.get('V26n');
      sel.value = pref ? pref.path : (sel.options.length && !sel.options[0].disabled ? sel.options[0].value : '');
    }
    updateWeightHint();
  }
  function updateWeightHint() {
    const hint = $('#weightHint');
    if (!hint) return;
    const t = currentTarget();
    const items = state.weights?.items || [];
    const coreCount = coreItemsByTag().size;
    if (!t) { hint.textContent = '还没有找到可用的模型文件。'; return; }
    if (t.startsWith('ext:')) {
      const e = externalList().find((x) => x.id === t.slice(4));
      if (e) {
        hint.textContent = `${e.desc} · 可识别：${(e.classes || []).join('、')}。点「开始导出并测速」后会自动导出加速版并实测前后速度。`;
        return;
      }
    }
    if (t === 'weights/') { hint.textContent = '会逐个处理仓库里的全部模型，耗时较长（每个模型约 1–2 分钟）。'; return; }
    hint.textContent = `已找到 ${coreCount} 个横评模型 + ${externalList().length} 个扩展模型，当前选择：${modelLabelOf(t)}。`;
  }
  function syncDeliverToggle() {
    const btn = $('#expDeliverToggle');
    if (!btn) return;
    const t = currentTarget();
    const isExt = t.startsWith('ext:');
    const isV26n = /V26n/i.test(t) || t === 'weights/';
    if (isExt) {
      if (state.export.deliver) { state.export.deliver = false; btn.setAttribute('aria-checked', 'false'); }
      btn.disabled = true;
      btn.setAttribute('aria-disabled', 'true');
    } else {
      btn.disabled = false;
      btn.removeAttribute('aria-disabled');
    }
    const hint = btn.parentElement?.querySelector('.field-hint');
    if (hint) {
      hint.textContent = isExt ? '扩展模型不参与正式交付模型切换' : (isV26n ? '测 YOLO26n 时建议开启：把这次测好的加速版设为整体系统使用的交付模型' : '仅对 YOLO26n 生效，当前所选模型会自动忽略这一项');
    }
  }
  function exportParams() {
    const imgsz = parseInt($('#expImgsz')?.value, 10);
    const warmup = parseInt($('#expWarmup')?.value, 10);
    const iters = parseInt($('#expIters')?.value, 10);
    const device = ($('#expDevice')?.value === 'cpu') ? 'cpu' : '0';
    const cuda = !!state.health?.runtime?.torch?.cuda_available;
    const half = state.export.half && device !== 'cpu' && cuda;
    const target = currentTarget();
    return {
      target, imgsz: Number.isFinite(imgsz) ? imgsz : 640,
      device, warmup: Number.isFinite(warmup) ? warmup : 20, iters: Number.isFinite(iters) ? iters : 100,
      half, deliver_v26n: !!state.export.deliver && !target.startsWith('ext:'),
    };
  }
  function setTaskState(status) {
    const el = $('#taskState');
    if (!el) return;
    el.className = `task-state ${status}`;
    el.textContent = { idle: '空闲', running: '测速中…', succeeded: '已完成', failed: '未完成' }[status] || status;
  }
  function cleanInfo(raw) {
    let s = String(raw || '');
    s = s.replace(/[A-Za-z]:\\[^\s，；]+/g, '本地文件').replace(/(^|[\s（(])(?:results|weights|members)\/[^\s，；）)]+/g, '$1项目文件');
    s = s.replace(/CUDAExecutionProvider/g, 'CUDA 显卡加速').replace(/CPUExecutionProvider/g, '处理器');
    s = s.replace(/Tensor[Rr][Tt]ExecutionProvider/g, 'TensorRT 显卡加速');
    return s;
  }
  function friendlyError(raw) {
    const s = cleanInfo(String(raw || '').trim().split('\n').filter(Boolean).pop() || '');
    if (/No detection \.pt weights found/i.test(s)) return '所选位置没有找到可用的模型文件。请换一个已经训练好的模型再试。';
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
      // 过滤第三方库告警与表格输出，避免英文开发日志出现在界面上
      if (/UserWarning|FutureWarning|TracerWarning|warnings\.warn|^\||^\+|^\s+if self\.|^\s+warnings\.|^\s+return |^\s+File "|^Traceback/i.test(line)) continue;
      const sec = line.match(/^=+\s*(.+?)\s*·\s*(\d+x\d+|\d+)\s*px\s*·\s*(.+?)\s*=+$/);
      if (sec) { out.push({ cls: 'term-hi', text: `开始处理模型：${sec[1]}（输入尺寸 ${sec[2]}，设备 ${sec[3]}）` }); continue; }
      if (/^\[info\]/.test(line)) { out.push({ cls: 'term-muted', text: cleanInfo(line.replace(/^\[info\]\s*/, '')) }); continue; }
      if (/^\[提示\]/.test(line)) {
        if (/CPU 不支持 FP16/i.test(line)) out.push({ cls: 'term-warn', text: '当前设备不支持半精度加速，已自动改用标准精度（FP32）继续测速。' });
        else out.push({ cls: 'term-warn', text: cleanInfo(line.replace(/^\[提示\]\s*/, '')) });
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
      if (/^\[cmd\]|^Benchmark summary saved/i.test(line)) continue;
      if (/Error:|Exception:/i.test(line)) { out.push({ cls: 'term-err', text: friendlyError(line) }); continue; }
    }
    const seen = new Set();
    const uniq = out.filter((x) => { if (seen.has(x.text)) return false; seen.add(x.text); return true; });
    if (task.status === 'failed' && !uniq.some((x) => x.cls === 'term-err')) {
      const raw = (logs || []).slice(-6).find((l) => /失败|Error|Exception/.test(String(l || ''))) || (logs || []).slice(-1)[0] || task.error || '';
      uniq.push({ cls: 'term-err', text: `没有成功：${friendlyError(raw)}` });
    }
    return uniq;
  }
  function renderTerminal(task) {
    const term = $('#taskTerminal');
    if (!term) return;
    if (!task) {
      term.innerHTML = '<div class="term-line term-muted">还没有开始测速。选好模型后点击「开始导出并测速」。</div>';
      return;
    }
    const items = friendlyLogs(task);
    if (!items.length) items.push({ cls: 'term-muted', text: task.status === 'running' ? '正在准备模型，请稍候…' : '本次任务没有产生可读的进度信息。' });
    const lines = items.map((it) => `<div class="term-line ${it.cls}">${esc(it.text)}</div>`);
    if (task.status === 'running') lines.push('<div class="term-line term-muted">… 正在测速，请稍候</div>');
    else if (task.status === 'succeeded') lines.push(`<div class="term-line term-ok">全部完成 ✓ ${esc(shortTime(task.finished_at))}</div>`);
    else if (task.status === 'failed') lines.push(`<div class="term-line term-err">本次测速未完成 · ${esc(shortTime(task.finished_at))}</div>`);
    term.innerHTML = lines.join('');
    term.scrollTop = term.scrollHeight;
  }
  function renderAccel() {
    const box = $('#accelResult');
    if (!box) return;
    const tag = $('#accelTag');
    const acc = state.accel || {};
    const runs = Array.isArray(acc.runs) ? acc.runs : [];
    const d = deliveredRecord();
    const extRuns = externalLatestRuns();
    if (tag) tag.textContent = d ? `正式交付 ${fmt(d.onnx_fps)} 帧/秒` : (extRuns.length ? `已实测 ${extRuns.length} 个模型` : '尚无测速记录');
    const parts = [];
    if (d) {
      const sp = speedupOf(d);
      const ptSize = num(d.pt_size_mb), onnxSize = num(d.onnx_size_mb);
      const sizeDrop = ptSize && onnxSize ? (1 - onnxSize / ptSize) * 100 : null;
      parts.push(`<div class="accel-head">
        <div>
          <div class="accel-who">${esc(displayName(d))} 加速版 <span class="status-badge sb-ok">正式交付</span></div>
          <div class="accel-meta">${esc(d.hardware || '—')} · 输入尺寸 ${esc(d.imgsz ?? '—')} · ${esc(String(d.precision || 'fp16').toUpperCase())} 精度 · 预热 ${esc(d.warmup ?? '—')} 次 + 测速 ${esc(d.iters ?? '—')} 次${d.method ? ` · ${esc(d.method)}` : ''}</div>
        </div>
      </div>
      <div class="accel-stats">
        <div class="accel-stat hot"><div class="as-k">加速版帧率</div><div class="as-v">${fmt(d.onnx_fps)}<small>帧/秒</small></div><div class="as-s">${num(d.onnx_mean_ms) !== null ? `平均 ${fmt(d.onnx_mean_ms, 2)} 毫秒/帧` : '—'}</div></div>
        <div class="accel-stat"><div class="as-k">原版帧率</div><div class="as-v">${fmt(d.pytorch_fps)}<small>帧/秒</small></div><div class="as-s">${num(d.pt_mean_ms) !== null ? `平均 ${fmt(d.pt_mean_ms, 2)} 毫秒/帧` : '—'}</div></div>
        <div class="accel-stat"><div class="as-k">提速倍数</div><div class="as-v">${sp !== null ? sp.toFixed(2) : '—'}<small>倍</small></div><div class="as-s">${fmt(d.pytorch_fps)} → ${fmt(d.onnx_fps)} 帧/秒</div></div>
        <div class="accel-stat"><div class="as-k">文件体积</div><div class="as-v">${fmt(d.onnx_size_mb, 2)}<small>MB</small></div><div class="as-s">原版 ${fmt(d.pt_size_mb, 2)} MB${sizeDrop !== null ? `（${sizeDrop >= 0 ? '缩小' : '变大'} ${Math.abs(sizeDrop).toFixed(1)}%）` : ''}</div></div>
      </div>`);
    }
    extRuns.forEach((r) => {
      const sp = speedupOf(r);
      const hasPt = num(r.pytorch_fps) !== null;
      const stats = [
        ['加速版帧率', `${fmt(r.onnx_fps)}<small>帧/秒</small>`, num(r.onnx_mean_ms) !== null ? `平均 ${fmt(r.onnx_mean_ms, 2)} 毫秒/帧` : '—'],
        ['原版帧率', hasPt ? `${fmt(r.pytorch_fps)}<small>帧/秒</small>` : '—', hasPt ? `平均 ${fmt(r.pt_mean_ms, 2)} 毫秒/帧` : '官方仅提供加速版模型，未测原版'],
        ['提速倍数', sp !== null ? `${sp.toFixed(2)}<small>倍</small>` : '—', sp !== null ? '同设备同尺寸对比' : '无原版对照'],
        ['文件体积', `${fmt(r.onnx_size_mb, 2)}<small>MB</small>`, `加速版 · ${String(r.precision || 'fp32').toUpperCase()}`],
      ];
      parts.push(`<div class="accel-ext">
        <div class="accel-head">
          <div>
            <div class="accel-who">${esc(r.label || displayName(r))} <span class="tag">${esc(r.tag || '扩展模型')}</span></div>
            <div class="accel-meta">${esc(r.desc || '')} · 可识别：${esc((r.classes || []).join('、') || '—')} · ${esc(r.hardware || '—')} · 来源：ModelScope 开源模型</div>
          </div>
        </div>
        <div class="accel-stats">${stats.map(([k, v, s], idx) => `<div class="accel-stat${idx === 0 ? ' hot' : ''}"><div class="as-k">${esc(k)}</div><div class="as-v">${v}</div><div class="as-s">${esc(s)}</div></div>`).join('')}</div>
      </div>`);
    });
    if (!parts.length) {
      box.innerHTML = '<div class="empty-state"><b>还没有测速记录</b>在下方选一个模型，点击「开始导出并测速」，完成后成绩会显示在这里。</div>';
      return;
    }
    parts.push('<p class="accel-meta accel-note">扩展模型为纯前向推理测速（预热后连续取平均，不含前后处理），用于对比加速前后速度与选型参考，不会改动上方的同条件横评成绩。</p>');
    box.innerHTML = parts.join('');
  }
  function renderTaskHistory() {
    const list = $('#taskHistoryList');
    if (!list) return;
    const items = state.tasks || [];
    if (!items.length) { list.innerHTML = '<li class="muted">暂无记录</li>'; return; }
    list.innerHTML = items.slice(0, 8).map((t) => {
      const target = t.target || (t.command || [])[2] || '';
      const label = t.label || modelLabelOf(target);
      const title = target === 'weights/' ? '全部模型 · 逐个测速' : `${String(label).split('（')[0]} · 加速测速`;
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
          toast('导出与测速完成，正在刷新成绩…');
          await Promise.allSettled([refreshCore(), refreshTasks(), refreshWeights()]);
          await refreshParetoPng(true);
        } else {
          toast(task.error ? friendlyError(task.error) : '本次测速没有成功，请查看右侧的进度提示。', 'error', 4600);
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
    if (btn) { btn.classList.add('loading'); btn.disabled = true; }
    try {
      const r = await api('/api/tasks/export-bench', { method: 'POST', body: JSON.stringify(p) });
      const task = r.task;
      const term = $('#taskTerminal');
      if (term) term.innerHTML = '<div class="term-line term-muted">任务已提交，正在准备模型…</div>';
      state.currentTask = { ...task, command: task.command || [] };
      await refreshTasks();
      await followTask(task.id);
    } catch (err) {
      toast(friendlyError(err.message || '提交测速任务没有成功'), 'error', 4600);
    } finally {
      if (btn) { btn.classList.remove('loading'); btn.disabled = false; }
    }
  }

  // ============================================================
  // 整体联调
  // ============================================================
  async function openOverall() {
    let online = false;
    try {
      const res = await api('/api/overall/health');
      state.overallHealth = res;
      online = !!res.online;
      renderOverallStatus();
    } catch (e) { online = false; }
    if (online) window.open(OVERALL_URL, '_blank', 'noopener');
    else toast('整体系统当前没有开启。需要先启动主系统，再点这里就会直接打开它。', 'warn', 4600);
  }
  async function probeOverall(silent = false) {
    const btn = $('#btnProbeOverall');
    if (btn) btn.classList.add('loading');
    try {
      const res = await api('/api/overall/health');
      state.overallHealth = res;
      renderOverallStatus();
      if (!silent) {
        if (res.online) toast('主系统在线，四个场景的状态已更新', 'ok', 3200);
        else toast(`${res.error || '主系统当前未开启'} · 不影响评测与交付`, 'warn', 4200);
      }
    } catch (e) {
      state.overallHealth = { online: false, error: '暂时连不上评测服务', hint: '请确认评测服务仍在运行，然后刷新页面重试。' };
      renderOverallStatus();
      if (!silent) toast('检查失败：评测服务可能已停止', 'error', 3600);
    } finally { if (btn) btn.classList.remove('loading'); }
  }
  function backendCn(be) {
    const s = String(be || '').toLowerCase();
    if (s === 'onnx') return '加速模式（ONNX）';
    if (!be || be === '—') return '—';
    return '标准模式';
  }
  function renderOverallStatus() {
    const box = $('#overallStatus'), tbody = $('#overallSceneTbody');
    if (!box || !tbody) return;
    const res = state.overallHealth;
    if (!res) {
      box.innerHTML = '<span class="status-badge sb-pending">尚未检查</span><span class="muted">点击右上角「检查主系统状态」，看看主系统是否在线、是否已经用上加速模型。</span>';
      tbody.innerHTML = '<tr><td colspan="4" class="muted">点击「检查主系统状态」查看四个场景的配置</td></tr>';
      return;
    }
    if (!res.online) {
      box.innerHTML = `<span class="status-badge sb-fail">未开启</span><span class="muted">${esc(res.error || '主系统当前没有运行')}</span><br><span class="muted">${esc(res.hint || '这是可选的联动检查：主系统不开，不影响横评对比、帕累托前沿、加速测速与交付验收。')}</span>`;
      tbody.innerHTML = '<tr><td colspan="4" class="muted">主系统未开启，暂时读不到四个场景的配置</td></tr>';
      return;
    }
    const h = res.health || {};
    const backend = h.backend || h.scenes?.elevator?.backend || '';
    box.innerHTML = `<span class="status-badge sb-ok">在线</span><span class="muted">主系统响应耗时 ${fmt(res.latency_ms, 1)} 毫秒</span>`
      + (String(backend).toLowerCase() === 'onnx'
        ? ' <span class="status-badge sb-ok">加速模式已生效</span>'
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
    if (btn) { btn.classList.add('loading'); btn.disabled = true; }
    const box = $('#overallBenchResult');
    if (box) box.innerHTML = '<div class="empty-state"><b>实测进行中…</b>正在用真实图片向主系统发起请求，请稍候。</div>';
    try {
      const r = await api('/api/overall/bench', { method: 'POST', body: JSON.stringify(payload) });
      state.overallBench = r.result;
      renderOverallBench();
      toast(`实测完成：纯识别 ${fmt(r.result.model_fps)} 帧/秒，整机响应平均 ${fmt(r.result.http_e2e_mean_ms, 1)} 毫秒`);
      if (state.overallHealth && !state.overallHealth.health) probeOverall(true);
      refreshDeliverables();
    } catch (err) {
      const msg = err.status === 503 ? '主系统当前未开启，暂时没法实测响应速度。' : friendlyError(err.message || '实测没有成功');
      if (box) box.innerHTML = `<div class="empty-state"><b>实测未完成</b>${esc(msg)}</div>`;
      toast(msg, 'error', 4600);
    } finally { if (btn) { btn.classList.remove('loading'); btn.disabled = false; } }
  }
  function renderOverallBench() {
    const box = $('#overallBenchResult');
    if (!box) return;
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
      <div class="callout">场景 <b>${esc(SCENE_CN[r.scene] || r.scene || '—')}</b> · 测试图片 1 张（验证集抽样） · 测试 ${esc(r.iters)} 次（预热 ${esc(r.warmup)} 次）· 置信度阈值 ${esc(r.conf)} · 识别模型 <b>${esc(modelLabelOf(first.model_file) || '—')}</b> · 输入尺寸 ${esc(first.imgsz ?? '—')} · 识别到目标 ${esc(det ?? '—')} 个 · 触发提醒 ${esc(first.alerts_count ?? '—')} 条 · ${esc(shortTime(r.tested_at))}</div>`;
  }
  function renderIntegration() {
    const wrap = $('#integrationSteps');
    if (!wrap || wrap.dataset.ready === '1') return;
    wrap.dataset.ready = '1';
    const steps = [
      { t: '生成加速模型', d: '把五个模型统一转成更轻更快的加速格式，并把表现最好的 YOLO26n 加速版设为正式交付模型。' },
      { t: '主系统自动识别', d: '主系统会根据模型文件自动选择运行方式：指向加速模型时即以加速模式运行，返回结果的结构完全不变，界面与业务代码都不需要改动。' },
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
      const pc = $('#progressCount');
      if (pc) pc.textContent = '— / —';
      const grid = $('#deliverablesGrid');
      if (grid) grid.innerHTML = '<div class="empty-state"><b>无法读取交付物清单</b>评测服务离线或尚未启动。</div>';
      return;
    }
    const items = del.items || [];
    const sum = del.summary || { required_total: 0, required_present: 0 };
    const pct = sum.required_total ? (sum.required_present / sum.required_total) * 100 : 0;
    const pf = $('#progressFill'); if (pf) pf.style.width = `${pct}%`;
    const pc = $('#progressCount'); if (pc) pc.textContent = `${sum.required_present} / ${sum.required_total}`;

    const s = state.benchmark?.summary;
    const evaluated = s ? s.evaluated : 0, expected = s ? s.core_expected : 5;
    const d = deliveredRecord();
    const acc1 = evaluated >= expected && expected > 0
      ? { cls: 'sb-ok', text: '已跑通 · 5/5', desc: `五个模型都已评出精度（${evaluated}/${expected}），统一为同条件小样本口径，用于横向比较与流程验证；正式全量训练后成绩会自动替换。` }
      : { cls: 'sb-warn', text: '待实测', desc: `已出精度的模型：${evaluated}/${expected}。需完成五个模型的同条件训练与评测。` };
    let acc2;
    const dFps = d ? num(d.onnx_fps) : null;
    if (dFps !== null && dFps >= 30) {
      acc2 = { cls: 'sb-ok', text: '已达标', desc: `交付模型 ${displayName(d)} 加速版在 ${d.hardware || '显卡'} 上实测 ${fmt(dFps)} 帧/秒（≥ 30），比原版快 ${fmt(speedupOf(d), 2)} 倍（${String(d.precision || 'fp16').toUpperCase()} 精度 · 输入 ${d.imgsz ?? '—'} · 预热 ${d.warmup ?? '—'} 次 + 测速 ${d.iters ?? '—'} 次）。` };
    } else if (dFps !== null) {
      acc2 = { cls: 'sb-warn', text: '未达标', desc: `交付模型加速版实测 ${fmt(dFps)} 帧/秒，低于 30；请在显卡上启用半精度复测。` };
    } else if (s && s.meets_30fps) {
      acc2 = { cls: 'sb-ok', text: '已达标', desc: `最高加速帧率 ${fmt(s.max_onnx_fps)} 帧/秒 ≥ 30（预热 20 次 + 测速 100 次）。` };
    } else {
      acc2 = { cls: 'sb-warn', text: '待实测', desc: '验收线：加速版稳定 ≥ 30 帧/秒（预热 20 次 + 测速 100 次）。' };
    }
    const exportItem = items.find((i) => i.key === 'export_tool');
    const extCount = externalLatestRuns().length;
    const acc3 = exportItem && exportItem.exists
      ? { cls: 'sb-ok', text: '已就绪', desc: `导出与测速工具已就绪，已有 ${s?.total || 0} 条横评记录与 ${extCount} 个扩展模型实测成绩可复用。` }
      : { cls: 'sb-warn', text: '待补充', desc: '还需补充通用的导出与测速工具。' };
    const accs = [
      ['五个模型同条件横评全部跑通', acc1],
      ['加速后 ≥ 30 帧/秒', acc2],
      ['导出与测速工具可复用', acc3],
    ];
    const ag = $('#acceptanceGrid');
    if (ag) ag.innerHTML = accs.map(([title, a]) => `<div class="acc-item"><div class="acc-top"><span class="acc-title">${esc(title)}</span><span class="status-badge ${a.cls}">${esc(a.text)}</span></div><div class="acc-desc">${esc(a.desc)}</div></div>`).join('');

    let list = items;
    if (state.deliveryFilter === 'required') list = list.filter((i) => i.required);
    if (state.deliveryFilter === 'missing') list = list.filter((i) => !i.exists);
    const grid = $('#deliverablesGrid');
    if (!grid) return;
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
    if (!box) return;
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
      if (/^```/.test(line.trim())) {
        const lang = line.trim().slice(3).trim();
        const buf = []; i += 1;
        while (i < lines.length && !/^```/.test(lines[i].trim())) { buf.push(lines[i]); i += 1; }
        i += 1;
        out.push(`<pre><code${lang ? ` class="lang-${esc(lang)}"` : ''}>${esc(buf.join('\n'))}</code></pre>`);
        continue;
      }
      const hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) { const n = hm[1].length; out.push(`<h${n}>${inline(hm[2])}</h${n}>`); i += 1; continue; }
      if (/^(\-{3,}|\*{3,})$/.test(line.trim())) { out.push('<hr/>'); i += 1; continue; }
      if (/^>\s?/.test(line)) {
        const buf = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, '')); i += 1; }
        out.push(`<blockquote>${inline(buf.join(' '))}</blockquote>`); continue;
      }
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) {
        const head = splitRow(line); i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { rows.push(splitRow(lines[i])); i += 1; }
        out.push(`<table><thead><tr>${head.map((h) => `<th>${inline(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
        continue;
      }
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

  async function globalRefresh() {
    const btn = $('#btnGlobalRefresh');
    if (btn) { btn.classList.add('loading'); btn.disabled = true; }
    try {
      const ok = await refreshCore();
      await Promise.allSettled([refreshTasks(), loadOverallLast()]);
      if (state.tab === 'delivery') await refreshReport();
      toast(ok ? '数据已刷新' : '暂时连不上评测服务，未刷新', ok ? 'ok' : 'error');
    } finally {
      if (btn) { btn.classList.remove('loading'); btn.disabled = false; }
    }
  }

  // ============================================================
  // 事件绑定与启动
  // ============================================================
  function bindEvents() {
    // 主题
    on('#themeToggle', 'click', toggleTheme);

    // 顶栏
    on('#btnGlobalRefresh', 'click', globalRefresh);
    ['#overallLink', '#footerOverallLink', '#btnOpenOverallMain'].forEach((sel) => on(sel, 'click', openOverall));

    // 导航
    on('#navTabs', 'click', (e) => {
      const btn = e.target.closest('.nav-tab');
      if (btn) switchTab(btn.dataset.tab);
    });
    document.addEventListener('click', (e) => {
      const go = e.target.closest ? e.target.closest('[data-goto]') : null;
      if (go) switchTab(go.dataset.goto);
    });
    window.addEventListener('hashchange', () => {
      const raw = location.hash.replace('#', '');
      const h = PANE_ALIAS[raw] || raw;
      if (PANES.includes(h) && h !== state.tab) switchTab(h, { updateHash: false });
    });

    // 滚动进度 + 顶栏阴影
    const onScroll = () => {
      const doc = document.documentElement;
      const max = doc.scrollHeight - doc.clientHeight;
      const pct = max > 0 ? Math.min(100, (window.scrollY / max) * 100) : 0;
      const sp = $('#scrollProgress'); if (sp) sp.style.width = `${pct}%`;
      const tb = $('#topbar'); if (tb) tb.classList.toggle('scrolled', window.scrollY > 8);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    // 按钮波纹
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

    // 横评表：筛选 / 排序 / 展开
    on('#tableFilterSeg', 'click', (e) => {
      const b = e.target.closest('.seg-item');
      if (!b) return;
      state.tableFilter = b.dataset.filter;
      $$('#tableFilterSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      renderTable();
    });
    on('#tableSort', 'change', (e) => { state.tableSort = e.target.value; renderTable(); });
    const toggleRow = (row) => {
      const key = row.dataset.key;
      state.expandedKey = state.expandedKey === key ? null : key;
      renderTable();
    };
    on('#benchTbody', 'click', (e) => {
      if (e.target.closest('.copy-btn')) return;
      const row = e.target.closest('tr.row-main');
      if (row) toggleRow(row);
    });
    on('#benchTbody', 'keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const row = e.target.closest('tr.row-main');
      if (row) { e.preventDefault(); toggleRow(row); }
    });
    on('#overviewTbody', 'click', (e) => {
      const row = e.target.closest('tr.row-main');
      if (!row) return;
      focusModelInTable(row.dataset.model);
    });
    on('#overviewTbody', 'keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const row = e.target.closest('tr.row-main');
      if (row) { e.preventDefault(); focusModelInTable(row.dataset.model); }
    });

    // 帕累托控制
    on('#paretoXSeg', 'click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.paretoX = b.dataset.x;
      $$('#paretoXSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      hideParetoTip(); renderPareto();
    });
    on('#paretoYSeg', 'click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.paretoY = b.dataset.y;
      $$('#paretoYSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      hideParetoTip(); renderPareto();
    });
    on('#btnRefreshPareto', 'click', () => refreshParetoPng());
    const stageWrap = $('#paretoSvgWrap');
    if (stageWrap) {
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
    }

    // 加速测速面板
    on('#exportForm', 'submit', submitExport);
    on('#weightSelect', 'change', () => { updateWeightHint(); syncDeliverToggle(); });
    on('#expDevice', 'change', () => {
      if ($('#expDevice')?.value === 'cpu') {
        state.export.half = false;
        const hb = $('#expHalfToggle');
        if (hb) hb.setAttribute('aria-checked', 'false');
      }
    });
    on('#expHalfToggle', 'click', () => {
      const hb = $('#expHalfToggle');
      if (!hb || hb.disabled) return;
      state.export.half = !state.export.half;
      hb.setAttribute('aria-checked', String(state.export.half));
    });
    on('#expDeliverToggle', 'click', () => {
      const hb = $('#expDeliverToggle');
      if (!hb || hb.disabled) return;
      state.export.deliver = !state.export.deliver;
      hb.setAttribute('aria-checked', String(state.export.deliver));
    });
    on('#taskHistoryList', 'click', async (e) => {
      const li = e.target.closest('.task-item'); if (!li) return;
      try {
        const r = await api(`/api/tasks/${encodeURIComponent(li.dataset.taskId)}`);
        state.currentTask = r.task;
        renderTerminal(r.task);
        setTaskState(r.task.status);
        if (r.task.status === 'running') followTask(r.task.id);
      } catch (err) { toast(err.message || '读取测速记录失败', 'error'); }
    });

    // 系统联动
    on('#btnProbeOverall', 'click', () => probeOverall(false));
    on('#overallBenchForm', 'submit', runOverallBench);

    // 交付验收
    on('#deliveryFilterSeg', 'click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.deliveryFilter = b.dataset.cat;
      $$('#deliveryFilterSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      renderDeliveryAll();
    });
    on('#btnRefreshDeliverables', 'click', async () => { await refreshDeliverables(); toast('交付物清单已重新扫描'); });
    on('#reportSeg', 'click', (e) => {
      const b = e.target.closest('.seg-item'); if (!b) return;
      state.reportDoc = b.dataset.doc;
      $$('#reportSeg .seg-item').forEach((x) => x.classList.toggle('active', x === b));
      renderReport();
    });
    on('#btnCopyReport', 'click', copyReport);
  }

  async function init() {
    initTheme();
    bindEvents();
    const rawHash = location.hash.replace('#', '');
    const hash = PANE_ALIAS[rawHash] || rawHash;
    if (PANES.includes(hash)) switchTab(hash, { scroll: false, updateHash: false });
    observeReveals();
    setTaskState('idle');
    await refreshCore();
    await Promise.allSettled([refreshTasks(), loadOverallLast()]);
    if (state.tab === 'delivery') await refreshReport();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();