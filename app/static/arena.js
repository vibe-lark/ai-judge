(function () {
  "use strict";

  const PAGE_MODE = window.location.pathname.includes("ai-judge") ? "ai_judge" : "arena";
  const IS_AI_JUDGE = PAGE_MODE === "ai_judge";
  const ACTIVE_STATUSES = new Set([
    "created",
    "joining",
    "connecting_feishu",
    "connecting_doubao",
    "running",
    "leaving",
  ]);

  const TRANSCRIPT_LIMIT = 50;
  const SECTION_PRESETS = [
    "开场",
    "第一组展示",
    "第一组点评",
    "第二组展示",
    "第二组点评",
    "第三组展示",
    "第三组点评",
    "中场休息",
    "总结颁奖",
  ];
  const DRAFT_KEY = `insighttalk:${PAGE_MODE}:draft`;
  const SESSION_KEY = `insighttalk:${PAGE_MODE}:session`;
  const PAGE_DRAFT_FIELD_IDS = [
    "meeting-no",
    "section-label",
    "commentary-prompt",
    "mic-trigger",
    "scoring-prompt",
    "codex-agent",
    "ai-judge-task-context",
    "ai-judge-commentary-prompt",
    "ai-judge-scoring-prompt",
  ];
  const DRAFT_FIELD_IDS = PAGE_DRAFT_FIELD_IDS;

  const state = {
    config: null,
    sessionId: "",
    sessionStatus: "idle",
    botLeft: false,
    micActive: false,
    pollTimer: null,
    busy: new Set(),
    arena: null,
    selectedSectionIds: new Set(),
    sectionLabelById: new Map(),
    transcriptTab: "asr",
    detail: {
      sectionId: "",
      source: "content",
      lines: [],
      savedText: "",
      savedAt: "",
      loadedText: "",
    },
  };

  const el = {};

  document.addEventListener("DOMContentLoaded", init);

  function byId(id) {
    return document.getElementById(id);
  }

  function init() {
    cache();
    applyPageMode();
    bindEvents();
    renderPresets();
    loadDraft();
    restoreCachedSession();
    loadApiState();
    loadConfig();
    renderSelectedCount();
  }

  function cache() {
    [
      "api-state",
      "notice",
      "settings-toggle",
      "settings-close",
      "settings-drawer",
      "settings-overlay",
      "detail-overlay",
      "detail-drawer",
      "detail-close",
      "detail-title",
      "detail-sub",
      "detail-source-tabs",
      "detail-save",
      "detail-content",
      "detail-meta",
      "meeting-no",
      "start-session",
      "stop-session",
      "refresh-state",
      "refresh-logs",
      "download-logs",
      "save-config",
      "authorize-feishu-token",
      "status-value",
      "status-meeting-id",
      "pill-status",
      "pill-asr",
      "pill-downstream",
      "pill-feishu",
      "pill-auto",
      "pill-mic",
      "pill-meeting",
      "ai-judge-state",
      "transcript-list",
      "transcript-total",
      "transcript-sub",
      "transcript-tabs",
      "tab-count-asr",
      "tab-count-feishu",
      "section-count",
      "section-list",
      "current-section-label",
      "preset-chips",
      "section-label",
      "mark-section",
      "clear-section-selection",
      "selected-count",
      "commentary-prompt",
      "mic-trigger",
      "scoring-prompt",
      "codex-agent",
      "mic-start",
      "mic-stop",
      "mic-hint",
      "score-run",
      "score-list",
      "log-list",
      "ai-judge-ark-api-key",
      "ai-judge-responses-base-url",
      "ai-judge-control-model",
      "ai-judge-text-model",
      "ai-judge-min-audio-ms",
      "ai-judge-max-audio-ms",
      "ai-judge-control-interval-ms",
      "ai-judge-silence-rms-threshold",
      "ai-judge-min-confidence",
      "ai-judge-reset-context-turns",
      "ai-judge-auto-section-enabled",
      "ai-judge-auto-summary-enabled",
      "ai-judge-auto-mic-enabled",
      "ai-judge-auto-score-enabled",
      "ai-judge-task-context",
      "ai-judge-commentary-prompt",
      "ai-judge-scoring-prompt",
    ].forEach((id) => {
      el[camel(id)] = byId(id);
    });
  }

  function camel(id) {
    return id.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
  }

  function applyPageMode() {
    document.querySelectorAll(".mode-nav a").forEach((link) => {
      link.classList.toggle("active", link.dataset.mode === PAGE_MODE);
    });
    document.querySelectorAll(".ai-judge-only").forEach((node) => {
      node.hidden = !IS_AI_JUDGE;
    });
    const title = IS_AI_JUDGE ? "飞聆 · AI 评委" : "飞聆 · 赛场专版";
    document.title = title;
    const brandTitle = document.querySelector(".brand-title");
    const brandSub = document.querySelector(".brand-subtitle");
    if (brandTitle) brandTitle.textContent = title;
    if (brandSub) {
      brandSub.textContent = IS_AI_JUDGE
        ? "自动赛场 · 语音控制分段 / 章节整理 / 受邀开麦 / 评分"
        : "受控赛场 · ASR 实时记录 / 开麦点评 / Codex 评分落表";
    }
    if (el.startSession) el.startSession.textContent = IS_AI_JUDGE ? "启动 AI 评委" : "加入会议";
  }

  function bindEvents() {
    el.startSession.addEventListener("click", startSession);
    el.stopSession.addEventListener("click", stopSession);
    el.refreshState.addEventListener("click", () => {
      refreshSession();
      refreshArena();
    });
    el.refreshLogs.addEventListener("click", refreshLogs);
    el.saveConfig.addEventListener("click", saveConfig);
    el.authorizeFeishuToken.addEventListener("click", authorizeFeishuToken);
    el.settingsToggle.addEventListener("click", () => setDrawer("settings", true));
    el.settingsClose.addEventListener("click", () => setDrawer("settings", false));
    el.settingsOverlay.addEventListener("click", () => setDrawer("settings", false));
    el.detailClose.addEventListener("click", () => setDrawer("detail", false));
    el.detailOverlay.addEventListener("click", () => setDrawer("detail", false));
    el.detailSourceTabs.addEventListener("click", (event) => {
      const btn = event.target.closest(".tab");
      if (!btn) return;
      switchDetailSource(btn.dataset.source || "content");
    });
    el.detailSave.addEventListener("click", saveSectionContent);
    el.transcriptTabs.addEventListener("click", (event) => {
      const btn = event.target.closest(".tab");
      if (!btn) return;
      const tab = btn.dataset.tab;
      if (!tab || tab === state.transcriptTab) return;
      state.transcriptTab = tab;
      el.transcriptTabs.querySelectorAll(".tab").forEach((node) => {
        node.classList.toggle("active", node.dataset.tab === tab);
      });
      renderTranscriptTab();
    });
    el.markSection.addEventListener("click", () => markSection(el.sectionLabel.value));
    el.clearSectionSelection.addEventListener("click", clearSelection);
    el.micStart.addEventListener("click", startMic);
    el.micStop.addEventListener("click", stopMic);
    el.scoreRun.addEventListener("click", runScore);
    DRAFT_FIELD_IDS.forEach((id) => {
      const node = byId(id);
      if (!node) return;
      node.addEventListener("input", saveDraft);
      node.addEventListener("change", saveDraft);
    });
    window.addEventListener("message", handleOauthMessage);
    window.addEventListener("beforeunload", stopPolling);
  }

  function renderPresets() {
    el.presetChips.replaceChildren();
    SECTION_PRESETS.forEach((label) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = label;
      chip.addEventListener("click", () => markSection(label));
      el.presetChips.appendChild(chip);
    });
  }

  /* ---------------- API helper ---------------- */

  async function api(path, options) {
    const init = {
      headers: { Accept: "application/json", ...(options && options.headers) },
      ...options,
    };
    if (init.body && !init.headers["Content-Type"]) {
      init.headers["Content-Type"] = "application/json";
    }
    const response = await fetch(path, init);
    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await response.json()
      : await response.text();
    if (!response.ok) {
      const detail = payload && typeof payload === "object" ? payload.detail : payload;
      throw new Error(detail || `${response.status} ${response.statusText}`);
    }
    return payload;
  }

  function withButtonLock(key, task) {
    state.busy.add(key);
    updateControls();
    return Promise.resolve()
      .then(task)
      .catch((error) => setNotice(error.message, "error"))
      .finally(() => {
        state.busy.delete(key);
        updateControls();
      });
  }

  /* ---------------- Config ---------------- */

  async function loadApiState() {
    setApiState("连接中", "pending");
    try {
      await api("/api/config");
      setApiState("已连接", "ok");
    } catch (error) {
      setApiState("连接失败", "error");
      setNotice(`连接后端失败：${error.message}`, "error");
    }
  }

  async function loadConfig() {
    try {
      state.config = await api("/api/config");
      fillConfig(state.config);
      loadDraft();
    } catch (error) {
      setNotice(`读取配置失败：${error.message}`, "error");
    }
  }

  async function saveConfig() {
    return withButtonLock("save", async () => {
      await persistConfig(readConfig());
      setNotice("配置已保存", "ok");
    });
  }

  async function persistConfig(config) {
    state.config = await api("/api/config", { method: "POST", body: JSON.stringify(config) });
    fillConfig(state.config);
    loadDraft();
    saveDraft();
    return state.config;
  }

  function fillConfig(config) {
    if (!config) return;
    const f = config.feishu || {};
    const a = config.asr || {};
    const d = config.doubao || {};
    const b = config.bridge || {};
    const j = config.ai_judge || {};
    setVal("feishu-app-id", f.app_id);
    setVal("feishu-app-secret", f.app_secret);
    setVal("feishu-user-access-token", f.user_access_token);
    setVal("feishu-x-tt-env", f.x_tt_env);
    setChk("feishu-x-use-ppe", f.x_use_ppe);
    setVal("asr-app-key", a.app_key);
    setVal("asr-access-key", a.access_key);
    setVal("asr-api-key", a.api_key);
    setVal("asr-resource-id", a.resource_id);
    setVal("asr-websocket-url", a.websocket_url);
    setVal("asr-language", a.language);
    setVal("asr-audio-frame-ms", a.audio_frame_ms);
    setVal("asr-end-window-size", a.end_window_size);
    setChk("asr-enable-speaker-info", a.enable_speaker_info);
    setChk("asr-enable-punc", a.enable_punc);
    setVal("doubao-app-id", d.app_id);
    setVal("doubao-access-key", d.access_key);
    setVal("doubao-app-key", d.app_key);
    setVal("doubao-resource-id", d.resource_id);
    setVal("doubao-model", d.model);
    setVal("doubao-speaker", d.speaker);
    setVal("doubao-websocket-url", d.websocket_url);
    setVal("doubao-speech-rate", d.speech_rate);
    setVal("doubao-loudness-rate", d.loudness_rate);
    setVal("doubao-asr-end-smooth-window-ms", d.asr_end_smooth_window_ms);
    setChk("doubao-enable-custom-vad", d.enable_custom_vad);
    setChk("doubao-enable-punc", d.enable_punc);
    setChk("doubao-enable-asr-twopass", d.enable_asr_twopass);
    setVal("bridge-doubao-input-frame-ms", b.doubao_input_frame_ms);
    setVal("bridge-feishu-output-frame-ms", b.feishu_output_frame_ms);
    setVal("bridge-playback-prebuffer-ms", b.playback_prebuffer_ms);
    setVal("bridge-playback-prebuffer-timeout-ms", b.playback_prebuffer_timeout_ms);
    setVal("ai-judge-ark-api-key", j.ark_api_key);
    setVal("ai-judge-responses-base-url", j.responses_base_url);
    setVal("ai-judge-control-model", j.control_model);
    setVal("ai-judge-text-model", j.text_model);
    setVal("ai-judge-min-audio-ms", j.min_audio_ms);
    setVal("ai-judge-max-audio-ms", j.max_audio_ms);
    setVal("ai-judge-control-interval-ms", j.control_interval_ms);
    setVal("ai-judge-silence-rms-threshold", j.silence_rms_threshold);
    setVal("ai-judge-min-confidence", j.min_confidence);
    setVal("ai-judge-reset-context-turns", j.reset_context_turns);
    setChk("ai-judge-auto-section-enabled", j.auto_section_enabled);
    setChk("ai-judge-auto-summary-enabled", j.auto_summary_enabled);
    setChk("ai-judge-auto-mic-enabled", j.auto_mic_enabled);
    setChk("ai-judge-auto-score-enabled", j.auto_score_enabled);
    setVal("ai-judge-task-context", j.task_context);
    setVal("ai-judge-commentary-prompt", j.commentary_prompt);
    setVal("ai-judge-scoring-prompt", j.scoring_prompt);
  }

  function readConfig() {
    // Clone the full config so hidden fields (tts, agent, extra asr flags) survive.
    const base = state.config ? JSON.parse(JSON.stringify(state.config)) : {};
    base.feishu = base.feishu || {};
    base.asr = base.asr || {};
    base.doubao = base.doubao || {};
    base.bridge = base.bridge || {};
    base.ai_judge = base.ai_judge || {};
    Object.assign(base.feishu, {
      app_id: getVal("feishu-app-id"),
      app_secret: getVal("feishu-app-secret"),
      user_access_token: getVal("feishu-user-access-token"),
      x_tt_env: getVal("feishu-x-tt-env"),
      x_use_ppe: getChk("feishu-x-use-ppe"),
    });
    Object.assign(base.asr, {
      app_key: getVal("asr-app-key"),
      access_key: getVal("asr-access-key"),
      api_key: getVal("asr-api-key"),
      resource_id: getVal("asr-resource-id"),
      websocket_url: getVal("asr-websocket-url"),
      language: getVal("asr-language"),
      audio_frame_ms: getNum("asr-audio-frame-ms", 200, 100, 200),
      end_window_size: getNum("asr-end-window-size", 800, 200, 5000),
      enable_speaker_info: getChk("asr-enable-speaker-info"),
      enable_punc: getChk("asr-enable-punc"),
    });
    Object.assign(base.doubao, {
      app_id: getVal("doubao-app-id"),
      access_key: getVal("doubao-access-key"),
      app_key: getVal("doubao-app-key"),
      resource_id: getVal("doubao-resource-id"),
      model: getVal("doubao-model"),
      speaker: getVal("doubao-speaker"),
      websocket_url: getVal("doubao-websocket-url"),
      speech_rate: getNum("doubao-speech-rate", 0, -50, 100),
      loudness_rate: getNum("doubao-loudness-rate", 0, -50, 100),
      asr_end_smooth_window_ms: getNum("doubao-asr-end-smooth-window-ms", 1800, 500, 50000),
      enable_custom_vad: getChk("doubao-enable-custom-vad"),
      enable_punc: getChk("doubao-enable-punc"),
      enable_asr_twopass: getChk("doubao-enable-asr-twopass"),
    });
    Object.assign(base.bridge, {
      doubao_input_frame_ms: getNum("bridge-doubao-input-frame-ms", 20, 20, 100),
      feishu_output_frame_ms: getNum("bridge-feishu-output-frame-ms", 20, 20, 100),
      playback_prebuffer_ms: getNum("bridge-playback-prebuffer-ms", 60, 0, 1000),
      playback_prebuffer_timeout_ms: getNum("bridge-playback-prebuffer-timeout-ms", 80, 0, 2000),
    });
    Object.assign(base.ai_judge, {
      ark_api_key: getVal("ai-judge-ark-api-key"),
      responses_base_url: getVal("ai-judge-responses-base-url"),
      control_model: getVal("ai-judge-control-model"),
      text_model: getVal("ai-judge-text-model"),
      min_audio_ms: getNum("ai-judge-min-audio-ms", 1600, 200, 30000),
      max_audio_ms: getNum("ai-judge-max-audio-ms", 6000, 500, 60000),
      control_interval_ms: getNum("ai-judge-control-interval-ms", 2500, 100, 60000),
      silence_rms_threshold: getNum("ai-judge-silence-rms-threshold", 120, 0, 5000),
      min_confidence: getFloat("ai-judge-min-confidence", 0.65, 0, 1),
      reset_context_turns: getNum("ai-judge-reset-context-turns", 60, 1, 500),
      auto_section_enabled: getChk("ai-judge-auto-section-enabled"),
      auto_summary_enabled: getChk("ai-judge-auto-summary-enabled"),
      auto_mic_enabled: getChk("ai-judge-auto-mic-enabled"),
      auto_score_enabled: getChk("ai-judge-auto-score-enabled"),
      task_context: getVal("ai-judge-task-context"),
      commentary_prompt: getVal("ai-judge-commentary-prompt"),
      scoring_prompt: getVal("ai-judge-scoring-prompt"),
    });
    return base;
  }

  /* ---------------- Session lifecycle ---------------- */

  async function startSession() {
    return withButtonLock("start", async () => {
      const meetingNo = el.meetingNo.value.trim();
      if (!meetingNo) throw new Error("会议号不能为空");
      saveDraft();
      const payload = {
        meeting_no: meetingNo,
        mode: PAGE_MODE,
        config: readConfig(),
      };
      const snapshot = await api("/api/sessions/start", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderSession(snapshot);
      await refreshArena();
      startPolling();
      refreshLogs().catch(() => {});
      setNotice(IS_AI_JUDGE ? "AI 评委已启动" : "赛场会话已启动", "ok");
    });
  }

  async function stopSession() {
    if (!state.sessionId) throw new Error("没有可离开的会话");
    return withButtonLock("stop", async () => {
      const snapshot = await api(`/api/sessions/${enc(state.sessionId)}/stop`, { method: "POST" });
      renderSession(snapshot);
      setNotice("已请求离开会议", "ok");
    });
  }

  function startPolling() {
    if (state.pollTimer) return;
    state.pollTimer = window.setInterval(() => {
      refreshSession();
      refreshArena();
    }, 2000);
  }

  function stopPolling() {
    if (!state.pollTimer) return;
    window.clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  async function refreshSession() {
    if (!state.sessionId) return;
    try {
      const snapshot = await api(`/api/sessions/${enc(state.sessionId)}`);
      renderSession(snapshot);
      if (!ACTIVE_STATUSES.has(snapshot.status || "")) {
        stopPolling();
      }
    } catch (error) {
      if (String(error.message).includes("session not found")) {
        clearCachedSession();
        renderIdle();
        setNotice("已清理失效会话缓存", "warn");
        return;
      }
      setNotice(`刷新会话失败：${error.message}`, "error");
      stopPolling();
    }
  }

  async function refreshArena() {
    if (!state.sessionId) return;
    try {
      const arena = await api(`/api/sessions/${enc(state.sessionId)}/arena/state?limit=${TRANSCRIPT_LIMIT}`);
      renderArena(arena);
    } catch (error) {
      if (!String(error.message).includes("arena mode")) {
        setNotice(`刷新赛场状态失败：${error.message}`, "error");
      }
    }
  }

  async function refreshLogs() {
    if (!state.sessionId) throw new Error("没有可刷新的会话日志");
    return withButtonLock("logs", async () => {
      const logs = await api(`/api/sessions/${enc(state.sessionId)}/logs`);
      renderLogs(logs);
    });
  }

  /* ---------------- Section ---------------- */

  async function markSection(label) {
    if (!state.sessionId) {
      setNotice("请先加入会议", "warn");
      return;
    }
    const value = (label || "").trim();
    if (!value) {
      setNotice("请填写分段名", "warn");
      return;
    }
    return withButtonLock("section", async () => {
      await api(`/api/sessions/${enc(state.sessionId)}/arena/sections`, {
        method: "POST",
        body: JSON.stringify({ label: value }),
      });
      el.sectionLabel.value = "";
      saveDraft();
      await refreshArena();
      setNotice(`已标记分段：${value}`, "ok");
    });
  }

  function clearSelection() {
    state.selectedSectionIds.clear();
    if (state.arena) renderSections(state.arena.sections || []);
    renderSelectedCount();
  }

  async function viewSectionDetail(sectionId, label) {
    state.detail = {
      sectionId,
      source: "content",
      lines: [],
      savedText: "",
      savedAt: "",
      loadedText: "",
    };
    el.detailTitle.textContent = label || "分段详情";
    el.detailSub.textContent = "加载中…";
    el.detailContent.value = "";
    el.detailContent.placeholder = "加载中…";
    el.detailContent.disabled = true;
    el.detailSave.disabled = true;
    el.detailMeta.textContent = "";
    updateDetailTabs("content");
    setDrawer("detail", true);
    try {
      const [lines, content] = await Promise.all([
        api(`/api/sessions/${enc(state.sessionId)}/arena/sections/${enc(sectionId)}/transcript`),
        api(`/api/sessions/${enc(state.sessionId)}/arena/sections/${enc(sectionId)}/content`),
      ]);
      state.detail.lines = Array.isArray(lines) ? lines : [];
      state.detail.savedText = String((content && content.text) || "");
      state.detail.savedAt = (content && content.updated_at) || "";
      el.detailSub.textContent =
        `ASR ${detailSourceLines("asr").length} / 飞书 ${detailSourceLines("feishu").length}`;
      el.detailContent.disabled = false;
      switchDetailSource("content", true);
      updateControls();
    } catch (error) {
      el.detailSub.textContent = "加载失败";
      el.detailContent.value = `加载失败：${error.message}`;
      el.detailContent.disabled = true;
      el.detailSave.disabled = true;
      el.detailMeta.textContent = "";
    }
  }

  function switchDetailSource(source, force) {
    if (!["content", "asr", "feishu"].includes(source)) source = "content";
    if (!force && isDetailDirty()) {
      const ok = window.confirm("当前文本框内容尚未保存，切换底稿会覆盖文本框内容，是否继续？");
      if (!ok) return;
    }
    state.detail.source = source;
    updateDetailTabs(source);
    const asrText = formatDetailSource("asr");
    const feishuText = formatDetailSource("feishu");
    let text = state.detail.savedText;
    let meta = state.detail.savedAt ? `章节内容已保存：${formatTime(state.detail.savedAt)}` : "章节内容尚未保存";
    if (source === "asr") {
      text = asrText;
      meta = `ASR 底稿 · ${detailSourceLines("asr").length} 条，保存后会写入章节内容`;
    } else if (source === "feishu") {
      text = feishuText;
      meta = `飞书字幕底稿 · ${detailSourceLines("feishu").length} 条，保存后会写入章节内容`;
    } else if (!text) {
      text = asrText || feishuText;
      meta = text
        ? "章节内容尚未保存，已自动载入可编辑底稿"
        : "章节内容尚未保存，且当前分段暂无字幕底稿";
    }
    el.detailContent.value = text;
    state.detail.loadedText = text;
    el.detailContent.placeholder = "可粘贴或整理本章节内容，保存后用于开麦点评和 Codex 评分";
    el.detailMeta.textContent = meta;
  }

  function updateDetailTabs(source) {
    el.detailSourceTabs.querySelectorAll(".tab").forEach((node) => {
      node.classList.toggle("active", node.dataset.source === source);
    });
  }

  function isDetailDirty() {
    return Boolean(state.detail.sectionId) && el.detailContent.value !== state.detail.loadedText;
  }

  function detailSourceLines(source) {
    return (state.detail.lines || []).filter((line) => line.source === source);
  }

  function formatDetailSource(source) {
    return detailSourceLines(source)
      .map((line) => {
        const speaker = String(line.speaker || "").trim();
        const text = String(line.text || "").trim();
        if (!text) return "";
        return speaker ? `${speaker}：${text}` : text;
      })
      .filter(Boolean)
      .join("\n");
  }

  async function saveSectionContent() {
    if (!state.sessionId || !state.detail.sectionId) return;
    return withButtonLock("detailSave", async () => {
      const content = await api(
        `/api/sessions/${enc(state.sessionId)}/arena/sections/${enc(state.detail.sectionId)}/content`,
        {
          method: "PATCH",
          body: JSON.stringify({ text: el.detailContent.value }),
        }
      );
      state.detail.savedText = String((content && content.text) || "");
      state.detail.savedAt = (content && content.updated_at) || "";
      state.detail.loadedText = state.detail.savedText;
      state.detail.source = "content";
      updateDetailTabs("content");
      el.detailMeta.textContent = state.detail.savedAt
        ? `章节内容已保存：${formatTime(state.detail.savedAt)}`
        : "章节内容已保存";
      await refreshArena();
      setNotice("章节内容已保存", "ok");
    });
  }

  /* ---------------- Mic (scenario 1) ---------------- */

  async function startMic() {
    if (!state.sessionId) throw new Error("请先加入会议");
    const sectionIds = Array.from(state.selectedSectionIds);
    return withButtonLock("mic", async () => {
      await api(`/api/sessions/${enc(state.sessionId)}/arena/mic/start`, {
        method: "POST",
        body: JSON.stringify({
          section_ids: sectionIds,
          system_prompt: el.commentaryPrompt.value.trim(),
          trigger_text: el.micTrigger.value.trim(),
        }),
      });
      await refreshArena();
      setNotice("已开麦，飞聆开始点评", "ok");
    });
  }

  async function stopMic() {
    if (!state.sessionId) return;
    return withButtonLock("mic", async () => {
      await api(`/api/sessions/${enc(state.sessionId)}/arena/mic/stop`, { method: "POST" });
      await refreshArena();
      setNotice("已关麦", "ok");
    });
  }

  /* ---------------- Score (scenario 2) ---------------- */

  async function runScore() {
    if (!state.sessionId) {
      setNotice("请先加入会议", "warn");
      return;
    }
    const sectionIds = Array.from(state.selectedSectionIds);
    const prompt = el.scoringPrompt.value.trim();
    if (!prompt) {
      setNotice("请填写评分提示词（含目标多维表格信息）", "warn");
      return;
    }
    return withButtonLock("score", async () => {
      await api(`/api/sessions/${enc(state.sessionId)}/arena/score`, {
        method: "POST",
        body: JSON.stringify({
          section_ids: sectionIds,
          system_prompt: prompt,
          codex_agent: el.codexAgent.value.trim(),
        }),
      });
      await refreshArena();
      setNotice("评分任务已提交，codex 正在落表…", "ok");
    });
  }

  /* ---------------- Rendering ---------------- */

  function renderSession(snapshot) {
    state.sessionId = snapshot.session_id || state.sessionId;
    state.sessionStatus = snapshot.status || "idle";
    state.botLeft = Boolean(snapshot.bot_left);
    cacheSession(snapshot);
    el.statusValue.textContent = state.sessionStatus;
    el.statusMeetingId.textContent = snapshot.meeting_id || "-";
    el.downloadLogs.hidden = !state.sessionId;
    el.downloadLogs.href = state.sessionId
      ? `/api/sessions/${enc(state.sessionId)}/logs/download`
      : "#";
    if (ACTIVE_STATUSES.has(state.sessionStatus)) startPolling();
    else stopPolling();
    updateControls();
  }

  function renderArena(arena) {
    if (!arena || typeof arena !== "object") return;
    state.arena = arena;
    state.micActive = Boolean(arena.mic_active);
    (arena.sections || []).forEach((s) => state.sectionLabelById.set(s.id, s.label));

    setPill(el.pillAsr, arena.asr_connected, "ASR " + (arena.asr_connected ? "在线" : "离线"));
    const downFrames = arena.downstream_frames || 0;
    setPill(el.pillDownstream, downFrames > 0, `下行音频 ${downFrames}`);
    setPill(el.pillFeishu, (arena.feishu_total || 0) > 0, `飞书字幕 ${arena.feishu_total || 0}`);
    renderAiJudgeState(arena.ai_judge || {});
    setPill(el.pillMic, arena.mic_active, arena.mic_active ? "麦克风 开" : "麦克风 关");
    el.sectionCount.textContent = String((arena.sections || []).length);
    el.currentSectionLabel.textContent = arena.current_section || "尚未标记分段";
    el.tabCountAsr.textContent = String(arena.transcript_total || 0);
    el.tabCountFeishu.textContent = String(arena.feishu_total || 0);

    renderTranscriptTab();
    renderSections(arena.sections || []);
    renderScores(arena.scores || []);
    renderMicHint(arena);
    updateControls();
  }

  function renderAiJudgeState(aiJudge) {
    const enabled = Boolean(aiJudge && aiJudge.enabled);
    const last = (aiJudge && aiJudge.last_control) || {};
    const actions = Array.isArray(last.actions) ? last.actions : [];
    const usefulActions = actions.filter((item) => item && item.type && item.type !== "none");
    const label = enabled
      ? `AI 控制 ${aiJudge.turns || 0}`
      : "AI 控制";
    setPill(el.pillAuto, enabled, label);
    if (!el.aiJudgeState) return;
    el.aiJudgeState.replaceChildren();
    if (!IS_AI_JUDGE) return;
    if (!enabled) {
      el.aiJudgeState.appendChild(empty("当前是手动赛场模式，AI 控制器未启用。"));
      return;
    }
    if (!last.updated_at) {
      el.aiJudgeState.appendChild(empty("等待有效会议语音窗口。"));
      return;
    }
    const item = document.createElement("div");
    item.className = "score-item";
    const row = document.createElement("div");
    row.className = "row1";
    const title = document.createElement("span");
    title.className = "labels";
    title.textContent = usefulActions.length
      ? usefulActions.map((action) => action.type).join("、")
      : "none";
    const tag = document.createElement("span");
    tag.className = "status-tag";
    tag.textContent = `置信度 ${formatConfidence(last.confidence)}`;
    row.append(title, tag);
    const out = document.createElement("div");
    out.className = "out";
    const summary = String(last.heard_summary || last.reason || "").trim();
    const meta = `音频 ${last.audio_ms || 0}ms · RMS ${last.rms || 0} · ${formatTime(last.updated_at)}`;
    out.textContent = `${summary || "无动作"}\n${meta}`;
    item.append(row, out);
    el.aiJudgeState.appendChild(item);
  }

  function renderMicHint(arena) {
    if (!el.micHint) return;
    const up = arena.upstream_frames || 0;
    const sec = Math.round((up * 20) / 1000);
    const text = (arena.last_agent_text || "").trim();
    if (up > 0) {
      el.micHint.textContent =
        `飞聆已上行 ${up} 帧（≈${sec}s）音频${text ? "：" + text.slice(0, 60) : ""}。若会议里听不到，说明该会议未播放 bot 音频。`;
    } else {
      el.micHint.textContent = "开麦后飞聆会先对所选分组进行点评，并保持多轮对话直到关麦。";
    }
  }

  function renderTranscriptTab() {
    const arena = state.arena || {};
    const isAsr = state.transcriptTab === "asr";
    const lines = (isAsr ? arena.transcript : arena.transcript_feishu) || [];
    el.transcriptTotal.textContent = String((isAsr ? arena.transcript_total : arena.feishu_total) || 0);
    el.transcriptSub.textContent = isAsr
      ? "ASR 2.0 · 实时 · 开麦用 · 最近 50 条"
      : "飞书字幕 · 后台 · 评分用 · 带真实姓名 · 最近 50 条";
    renderTranscriptInto(el.transcriptList, lines, true);
  }

  function renderTranscriptInto(container, lines, withDividers) {
    if (!container) return;
    const nearBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight < 60;
    container.replaceChildren();
    if (!lines.length) {
      container.appendChild(empty("暂无字幕"));
      return;
    }
    const frag = document.createDocumentFragment();
    let lastSection = "__init__";
    lines.forEach((line) => {
      if (withDividers && line.section_id !== lastSection) {
        lastSection = line.section_id;
        const label = state.sectionLabelById.get(line.section_id);
        if (label) {
          const div = document.createElement("div");
          div.className = "section-divider";
          div.textContent = label;
          frag.appendChild(div);
        }
      }
      const row = document.createElement("div");
      row.className = "transcript-line";
      const chip = document.createElement("span");
      chip.className = "speaker-chip";
      chip.textContent = line.speaker || "未知";
      const body = document.createElement("div");
      body.className = "transcript-body";
      const text = document.createElement("div");
      text.className = "transcript-text";
      text.textContent = line.text || "";
      const meta = document.createElement("div");
      meta.className = "transcript-meta";
      meta.textContent = `${formatMs(line.audio_start_ms)} · ${formatTime(line.created_at)}`;
      body.append(text, meta);
      row.append(chip, body);
      frag.appendChild(row);
    });
    container.appendChild(frag);
    if (withDividers && nearBottom) container.scrollTop = container.scrollHeight;
  }

  function renderSections(sections) {
    const valid = new Set(sections.map((s) => s.id));
    state.selectedSectionIds = new Set(
      Array.from(state.selectedSectionIds).filter((id) => valid.has(id))
    );
    el.sectionList.replaceChildren();
    if (!sections.length) {
      el.sectionList.appendChild(empty("暂无分段，点击上方预设或自定义标记"));
      renderSelectedCount();
      return;
    }
    const frag = document.createDocumentFragment();
    sections.forEach((section, index) => {
      const item = document.createElement("label");
      const selected = state.selectedSectionIds.has(section.id);
      item.className = selected ? "section-item selected" : "section-item";
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = selected;
      input.addEventListener("change", () => {
        if (input.checked) state.selectedSectionIds.add(section.id);
        else state.selectedSectionIds.delete(section.id);
        renderSections(sections);
      });
      const body = document.createElement("div");
      body.className = "body";
      const title = document.createElement("div");
      title.className = "title";
      const name = document.createElement("span");
      name.textContent = `#${index + 1} ${section.label}`;
      const detail = document.createElement("button");
      detail.type = "button";
      detail.className = "link-btn";
      detail.textContent = "查看详情";
      detail.addEventListener("click", (event) => {
        event.preventDefault();
        viewSectionDetail(section.id, section.label);
      });
      title.append(name, detail);
      const sub = document.createElement("div");
      sub.className = "sub";
      const ended = section.ended_at ? formatTime(section.ended_at) : "进行中";
      sub.textContent = `${formatTime(section.started_at)} ~ ${ended} · ASR ${section.asr_count || 0} / 飞书 ${section.feishu_count || 0}`;
      body.append(title, sub);
      item.append(input, body);
      frag.appendChild(item);
    });
    el.sectionList.appendChild(frag);
    renderSelectedCount();
  }

  function renderScores(scores) {
    el.scoreList.replaceChildren();
    if (!scores.length) {
      el.scoreList.appendChild(empty("尚未发起评分"));
      return;
    }
    const frag = document.createDocumentFragment();
    scores
      .slice()
      .reverse()
      .forEach((score) => {
        const item = document.createElement("div");
        item.className = "score-item";
        const row1 = document.createElement("div");
        row1.className = "row1";
        const labels = document.createElement("span");
        labels.className = "labels";
        labels.textContent = (score.section_labels || []).join("、") || "未选择分段";
        const tag = document.createElement("span");
        tag.className = "status-tag";
        tag.dataset.status = score.status;
        tag.textContent = scoreStatusText(score.status);
        row1.append(labels, tag);
        const out = document.createElement("div");
        out.className = "out";
        out.textContent = score.error || score.output || (score.status === "running" ? "codex 执行中…" : "");
        item.append(row1, out);
        frag.appendChild(item);
      });
    el.scoreList.appendChild(frag);
  }

  function renderLogs(logs) {
    el.logList.replaceChildren();
    if (!Array.isArray(logs) || !logs.length) {
      el.logList.appendChild(empty("暂无日志"));
      return;
    }
    const frag = document.createDocumentFragment();
    logs.forEach((entry) => {
      const row = document.createElement("div");
      row.className = "log-row";
      const meta = document.createElement("div");
      meta.className = "log-meta";
      meta.textContent = `${formatTime(entry.ts)} · ${entry.side || "app"} · ${entry.event || "event"}`;
      const code = document.createElement("code");
      code.textContent = summarizeLog(entry);
      row.append(meta, code);
      frag.appendChild(row);
    });
    el.logList.appendChild(frag);
  }

  function summarizeLog(entry) {
    const data = entry.data || {};
    const priority = data.text || data.error || data.label;
    if (priority) return String(priority);
    const keys = Object.keys(data);
    return keys.length ? JSON.stringify(data) : "{}";
  }

  function renderSelectedCount() {
    el.selectedCount.textContent = String(state.selectedSectionIds.size);
    updateControls();
  }

  function renderIdle() {
    state.sessionId = "";
    state.sessionStatus = "idle";
    state.micActive = false;
    state.arena = null;
    state.selectedSectionIds.clear();
    el.statusValue.textContent = "idle";
    el.statusMeetingId.textContent = "-";
    el.transcriptTotal.textContent = "0";
    el.tabCountAsr.textContent = "0";
    el.tabCountFeishu.textContent = "0";
    el.sectionCount.textContent = "0";
    el.currentSectionLabel.textContent = "尚未标记分段";
    el.transcriptList.replaceChildren(empty("加入会议后，发言将实时转写并落库"));
    el.sectionList.replaceChildren(empty("暂无分段"));
    el.scoreList.replaceChildren(empty("尚未发起评分"));
    el.logList.replaceChildren(empty("暂无日志"));
    setPill(el.pillAsr, false, "ASR");
    setPill(el.pillDownstream, false, "下行音频 0");
    setPill(el.pillFeishu, false, "飞书字幕 0");
    setPill(el.pillAuto, false, "AI 控制");
    setPill(el.pillMic, false, "麦克风");
    if (el.aiJudgeState) {
      el.aiJudgeState.replaceChildren(
        empty(IS_AI_JUDGE ? "启动后，控制模型会根据会议语音自动判断动作。" : "当前是手动赛场模式，AI 控制器未启用。")
      );
    }
    el.downloadLogs.hidden = true;
    renderSelectedCount();
    updateControls();
  }

  /* ---------------- Controls ---------------- */

  function updateControls() {
    const active = ACTIVE_STATUSES.has(state.sessionStatus);
    const hasSession = Boolean(state.sessionId);
    const running = state.sessionStatus === "running";
    const canStop = hasSession && active && state.sessionStatus !== "leaving" && !state.botLeft;
    const showStop = canStop || state.busy.has("stop");

    el.startSession.hidden = showStop;
    el.stopSession.hidden = !showStop;
    el.startSession.disabled = showStop || state.busy.has("start");
    el.stopSession.disabled = state.busy.has("stop") || !canStop;
    el.refreshState.disabled = !hasSession;
    el.refreshLogs.disabled = !hasSession || state.busy.has("logs");
    el.markSection.disabled = !running || state.busy.has("section");
    el.saveConfig.disabled = state.busy.has("save") || state.busy.has("feishuAuth");
    el.authorizeFeishuToken.disabled = state.busy.has("feishuAuth") || state.busy.has("save");

    const hasSelection = state.selectedSectionIds.size > 0;
    el.micStart.hidden = state.micActive;
    el.micStop.hidden = !state.micActive;
    el.micStart.disabled = !running || state.busy.has("mic");
    el.micStop.disabled = state.busy.has("mic");
    el.scoreRun.disabled = !running || state.busy.has("score");
    el.clearSectionSelection.disabled = !hasSelection;
    if (el.detailSave) {
      el.detailSave.disabled = !state.detail.sectionId || state.busy.has("detailSave");
    }
  }

  /* ---------------- small helpers ---------------- */

  function setDrawer(which, open) {
    const drawer = which === "settings" ? el.settingsDrawer : el.detailDrawer;
    const overlay = which === "settings" ? el.settingsOverlay : el.detailOverlay;
    drawer.hidden = !open;
    overlay.hidden = !open;
    if (which === "settings") el.settingsToggle.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function setPill(node, on, text) {
    if (!node) return;
    node.dataset.on = on ? "true" : "false";
    const labelNode = node.querySelector(".lbl");
    if (labelNode && text) labelNode.textContent = text;
  }

  function setApiState(text, tone) {
    el.apiState.textContent = text;
    el.apiState.dataset.tone = tone;
  }

  function setNotice(text, tone) {
    el.notice.textContent = text;
    el.notice.dataset.tone = tone || "";
  }

  function empty(text) {
    const node = document.createElement("div");
    node.className = "empty";
    node.textContent = text;
    return node;
  }

  function scoreStatusText(status) {
    return { running: "评分中", done: "已落表", failed: "失败" }[status] || status || "-";
  }

  function formatTime(value) {
    if (!value) return "-";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return date.toLocaleTimeString("zh-CN", { hour12: false });
  }

  function formatMs(ms) {
    const total = Math.max(0, Math.round((Number(ms) || 0) / 1000));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function formatConfidence(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "-";
    return number.toFixed(2);
  }

  function enc(value) {
    return encodeURIComponent(value);
  }

  function setVal(id, value) {
    const node = byId(id);
    if (node && value !== undefined && value !== null) node.value = value;
  }

  function setChk(id, value) {
    const node = byId(id);
    if (node) node.checked = Boolean(value);
  }

  function getVal(id) {
    const node = byId(id);
    return node ? node.value.trim() : "";
  }

  function getChk(id) {
    const node = byId(id);
    return Boolean(node && node.checked);
  }

  function getNum(id, fallback, min, max) {
    const node = byId(id);
    if (!node) return fallback;
    const value = Number.parseInt(node.value, 10);
    if (!Number.isFinite(value)) return fallback;
    return Math.min(Math.max(value, min), max);
  }

  function getFloat(id, fallback, min, max) {
    const node = byId(id);
    if (!node) return fallback;
    const value = Number.parseFloat(node.value);
    if (!Number.isFinite(value)) return fallback;
    return Math.min(Math.max(value, min), max);
  }

  /* ---------------- Draft + session cache ---------------- */

  function saveDraft() {
    try {
      const fields = {};
      DRAFT_FIELD_IDS.forEach((id) => {
        const node = byId(id);
        if (!node) return;
        fields[id] = node.type === "checkbox" ? Boolean(node.checked) : node.value;
      });
      window.localStorage.setItem(
        DRAFT_KEY,
        JSON.stringify({
          version: 2,
          fields,
        })
      );
    } catch (error) {
      /* ignore */
    }
  }

  function loadDraft() {
    let draft = null;
    try {
      draft = JSON.parse(window.localStorage.getItem(DRAFT_KEY) || "null");
    } catch (error) {
      draft = null;
    }
    if (!draft) return;
    const fields = draft.fields && typeof draft.fields === "object"
      ? draft.fields
      : legacyDraftFields(draft);
    DRAFT_FIELD_IDS.forEach((id) => {
      if (!Object.prototype.hasOwnProperty.call(fields, id)) return;
      const node = byId(id);
      if (!node) return;
      const value = fields[id];
      if (node.type === "checkbox") {
        node.checked = Boolean(value);
      } else if (value !== undefined && value !== null) {
        node.value = String(value);
      }
    });
  }

  function legacyDraftFields(draft) {
    return {
      "commentary-prompt": draft.commentary,
      "mic-trigger": draft.trigger,
      "scoring-prompt": draft.scoring,
      "codex-agent": draft.codex,
    };
  }

  function cacheSession(snapshot) {
    if (!snapshot || !snapshot.session_id) return;
    try {
      window.localStorage.setItem(
        SESSION_KEY,
        JSON.stringify({
          session_id: snapshot.session_id,
          status: snapshot.status || state.sessionStatus,
          meeting_id: snapshot.meeting_id || "",
          bot_left: Boolean(snapshot.bot_left),
        })
      );
    } catch (error) {
      /* ignore */
    }
  }

  function clearCachedSession() {
    try {
      window.localStorage.removeItem(SESSION_KEY);
    } catch (error) {
      /* ignore */
    }
  }

  function restoreCachedSession() {
    let cached = null;
    try {
      cached = JSON.parse(window.localStorage.getItem(SESSION_KEY) || "null");
    } catch (error) {
      cached = null;
    }
    if (!cached || !cached.session_id) {
      renderIdle();
      return;
    }
    renderSession(cached);
    refreshSession();
    refreshArena();
  }

  /* ---------------- OAuth ---------------- */

  async function authorizeFeishuToken() {
    return withButtonLock("feishuAuth", async () => {
      const config = readConfig();
      if (!config.feishu.app_id || !config.feishu.app_secret) {
        throw new Error("飞书 app_id/app_secret 不能为空");
      }
      const authWindow = window.open("about:blank", "_blank");
      if (!authWindow) throw new Error("浏览器阻止了授权窗口，请允许弹窗后重试");
      try {
        await persistConfig(config);
        const params = new URLSearchParams({
          redirect_uri: `${window.location.origin}/api/feishu/oauth/callback`,
        });
        const payload = await api(`/api/feishu/oauth/authorize-url?${params.toString()}`);
        authWindow.location.href = payload.authorize_url;
        setNotice("已打开飞书授权页，完成后刷新可选 user_access_token", "ok");
      } catch (error) {
        authWindow.close();
        throw error;
      }
    });
  }

  async function handleOauthMessage(event) {
    if (event.origin !== window.location.origin) return;
    const data = event.data;
    if (!data || typeof data !== "object" || data.type !== "insighttalk:feishu-oauth") return;
    if (!data.ok) {
      setNotice(data.message || "飞书授权失败", "error");
      return;
    }
    await loadConfig();
    setNotice("飞书授权完成，可选 user_access_token 已刷新", "ok");
  }
})();
