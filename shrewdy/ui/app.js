(function () {
  "use strict";

  const chatEl = document.getElementById("chat");
  const emptyState = document.getElementById("empty-state");
  const composer = document.getElementById("composer");
  const composerAvatar = document.getElementById("composer-avatar");
  const input = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const thinkToggle = document.getElementById("think-toggle");
  const llamaStatus = document.getElementById("llama-status");
  const llamaStatusText = document.getElementById("llama-status-text");
  const voiceToggle = document.getElementById("voice-toggle");
  const voiceLabel = document.getElementById("voice-label");
  const remindersToggle = document.getElementById("reminders-toggle");
  const remindersDrawer = document.getElementById("reminders-drawer");
  const remindersList = document.getElementById("reminders-list");
  const remindersRefresh = document.getElementById("reminders-refresh");
  const remindersClose = document.getElementById("reminders-close");
  const remindersCount = document.getElementById("reminders-count");
  const fileInput = document.getElementById("file-input");
  const attachButton = document.getElementById("attach-button");
  const attachmentPreview = document.getElementById("attachment-preview");
  const micButton = document.getElementById("mic-button");
  const voiceStatus = document.getElementById("voice-status");
  const assistantNameEl = document.getElementById("assistant-name");
  const brandMarkEl = document.getElementById("brand-mark");
  const emptyMarkEl = document.getElementById("empty-mark");
  const emptyHintEl = document.getElementById("empty-hint");
  const settingsToggle = document.getElementById("settings-toggle");
  const settingsModal = document.getElementById("settings-modal");
  const settingsBackdrop = document.getElementById("settings-backdrop");
  const settingsClose = document.getElementById("settings-close");
  const settingsCancel = document.getElementById("settings-cancel");
  const settingsForm = document.getElementById("settings-form");
  const settingsError = document.getElementById("settings-error");
  const settingsSave = document.getElementById("settings-save");
  const settingsNotice = document.getElementById("settings-notice");
  const settingAssistantName = document.getElementById("setting-assistant-name");
  const settingBackendMode = document.getElementById("setting-backend-mode");
  const settingLocalBackendFields = document.getElementById(
    "setting-local-backend-fields"
  );
  const settingCloudBackendFields = document.getElementById(
    "setting-cloud-backend-fields"
  );
  const settingProviderPreset = document.getElementById(
    "setting-provider-preset"
  );
  const settingApiBaseUrl = document.getElementById("setting-api-base-url");
  const settingApiKey = document.getElementById("setting-api-key");
  const settingApiModel = document.getElementById("setting-api-model");
  const settingModelPath = document.getElementById("setting-model-path");
  const settingLlamaServerPath = document.getElementById(
    "setting-llama-server-path"
  );
  const settingWakeWordModel = document.getElementById("setting-wake-word-model");
  const settingWakeWordThreshold = document.getElementById(
    "setting-wake-word-threshold"
  );
  const settingWindowIconPath = document.getElementById(
    "setting-window-icon-path"
  );
  const settingAvatarMode = document.getElementById("setting-avatar-mode");
  const settingAvatarDir = document.getElementById("setting-avatar-dir");
  const settingAvatarIdlePath = document.getElementById(
    "setting-avatar-idle-path"
  );
  const settingAvatarTypingPath = document.getElementById(
    "setting-avatar-typing-path"
  );
  const avatarCustomImage = document.getElementById("avatar-custom-image");
  const avatarSettingsPreview = document.getElementById(
    "avatar-settings-preview"
  );
  const avatarPreviewIdle = document.getElementById("avatar-preview-idle");
  const avatarPreviewTyping = document.getElementById("avatar-preview-typing");
  const setupModal = document.getElementById("setup-modal");
  const setupForm = document.getElementById("setup-form");
  const setupError = document.getElementById("setup-error");
  const setupNotice = document.getElementById("setup-notice");
  const setupSave = document.getElementById("setup-save");
  const setupLater = document.getElementById("setup-later");
  const setupAssistantName = document.getElementById("setup-assistant-name");
  const setupModelPath = document.getElementById("setup-model-path");
  const setupLlamaServerPath = document.getElementById(
    "setup-llama-server-path"
  );
  const setupWakeWordModel = document.getElementById("setup-wake-word-model");

  let thinkMode = "auto";
  let streaming = false;
  let recording = false;
  let dictationBusy = false;
  let voiceActive = false;
  let remindersOpen = false;
  let settingsOpen = false;
  let setupOpen = false;
  let currentSettings = {
    assistant_name: "Shrewdy",
    wake_word_model: "hey_shrewdy",
    wake_word_threshold: 0.5,
    model_path: "",
    llama_server_path: "",
    setup_completed: false,
    window_icon_path: "",
    avatar_mode: "animated",
    avatar_dir: "",
    avatar_idle_path: "",
    avatar_typing_path: "",
    backend_mode: "local",
    api_base_url: "",
    api_key: "",
    api_model: "",
  };
  let pendingFiles = [];
  let nextFileId = 0;
  let avatarState = "idle";
  let avatarReplyTimer = null;
  let avatarMode = "animated";
  let avatarAssetGeneration = 0;
  const failedAvatarAssets = new Set();

  const AVATAR_STATES = [
    "idle",
    "typing",
    "thinking",
    "listening",
    "replying",
  ];

  const PROVIDER_PRESET_BASE_URLS = {
    custom: "",
    openrouter: "https://openrouter.ai/api/v1",
    gemini: "https://generativelanguage.googleapis.com/v1beta/openai",
    claude: "https://api.anthropic.com/v1",
    openai: "https://api.openai.com/v1",
  };

  const THINK_MODES = ["auto", "on", "off"];
  const THINK_MODE_UI = {
    auto: {
      label: "Auto",
      title:
        "Thinking mode: Auto — automatically reasons on complex or tool-heavy prompts (click for Think: ON)",
      pressed: "mixed",
    },
    on: {
      label: "Think: ON",
      title:
        "Thinking mode: Think ON — forces reasoning for the next message (click for Think: OFF)",
      pressed: "true",
    },
    off: {
      label: "Think: OFF",
      title:
        "Thinking mode: Think OFF — disables reasoning for the next message (click for Auto)",
      pressed: "false",
    },
  };

  const REMINDER_MUTATING_TOOLS = new Set([
    "set_reminder",
    "cancel_reminder",
    "delete_reminder",
    "complete_reminder",
    "update_reminder",
    "edit_reminder",
  ]);

  function setAvatarState(state) {
    const nextState = AVATAR_STATES.includes(state) ? state : "idle";
    if (!composerAvatar || nextState === avatarState) {
      return;
    }
    avatarState = nextState;
    for (const candidate of AVATAR_STATES) {
      composerAvatar.classList.toggle(
        `state-${candidate}`,
        candidate === nextState
      );
    }
    updateAvatarCustomImage();
  }

  function normalizeAvatarMode(value) {
    return value === "photo" ? "photo" : "animated";
  }

  function normalizeBackendMode(value) {
    return value === "cloud" ? "cloud" : "local";
  }

  function detectProviderPreset(baseUrl) {
    const normalized = String(baseUrl || "")
      .trim()
      .replace(/\/+$/, "");
    if (!normalized) {
      return "custom";
    }
    for (const [key, presetUrl] of Object.entries(
      PROVIDER_PRESET_BASE_URLS,
    )) {
      if (key !== "custom" && presetUrl === normalized) {
        return key;
      }
    }
    return "custom";
  }

  function updateBackendFields() {
    const mode = normalizeBackendMode(settingBackendMode?.value);
    if (settingLocalBackendFields) {
      settingLocalBackendFields.hidden = mode === "cloud";
    }
    if (settingCloudBackendFields) {
      settingCloudBackendFields.hidden = mode !== "cloud";
    }
  }

  function updateApiKeyPlaceholder(settings) {
    if (!settingApiKey) {
      return;
    }
    const hasSaved = Boolean(settings && settings.api_key);
    settingApiKey.placeholder = hasSaved
      ? "•••••••• saved — leave blank to keep"
      : "Paste API key";
  }

  function settingsHasCustomAvatar(settings) {
    if (!settings) {
      return false;
    }
    return Boolean(
      String(settings.avatar_idle_path || "").trim() ||
        String(settings.avatar_typing_path || "").trim() ||
        String(settings.avatar_dir || "").trim()
    );
  }

  function avatarAssetUrl(kind) {
    return `/assets/custom-avatar?kind=${encodeURIComponent(
      kind
    )}&v=${avatarAssetGeneration}`;
  }

  function hideCustomAvatar() {
    if (!avatarCustomImage || !composerAvatar) {
      return;
    }
    avatarCustomImage.onload = null;
    avatarCustomImage.onerror = null;
    avatarCustomImage.removeAttribute("src");
    avatarCustomImage.dataset.requestedUrl = "";
    avatarCustomImage.hidden = true;
    composerAvatar.classList.remove("has-custom-avatar");
  }

  function loadComposerAvatarAsset(kind, fallbackKind) {
    if (!avatarCustomImage || !composerAvatar) {
      return;
    }
    const url = avatarAssetUrl(kind);
    if (failedAvatarAssets.has(url)) {
      if (fallbackKind && fallbackKind !== kind) {
        loadComposerAvatarAsset(fallbackKind, null);
      } else {
        hideCustomAvatar();
      }
      return;
    }
    avatarCustomImage.dataset.requestedUrl = url;
    avatarCustomImage.onload = () => {
      if (avatarCustomImage.dataset.requestedUrl !== url) {
        return;
      }
      avatarCustomImage.hidden = false;
      composerAvatar.classList.add("has-custom-avatar");
    };
    avatarCustomImage.onerror = () => {
      if (avatarCustomImage.dataset.requestedUrl !== url) {
        return;
      }
      failedAvatarAssets.add(url);
      if (fallbackKind && fallbackKind !== kind) {
        loadComposerAvatarAsset(fallbackKind, null);
      } else {
        hideCustomAvatar();
      }
    };
    avatarCustomImage.src = url;
  }

  function updateAvatarCustomImage(settings) {
    const active = settings || currentSettings;
    if (!composerAvatar || !avatarCustomImage) {
      return;
    }
    if (!settingsHasCustomAvatar(active)) {
      hideCustomAvatar();
      return;
    }
    if (avatarMode === "photo") {
      loadComposerAvatarAsset("idle", null);
      return;
    }
    if (avatarState === "idle" || avatarState === "listening") {
      loadComposerAvatarAsset("idle", null);
    } else {
      loadComposerAvatarAsset("typing", "idle");
    }
  }

  function setPreviewImage(image, url) {
    if (!image) {
      return;
    }
    if (!url) {
      image.onload = null;
      image.onerror = null;
      image.removeAttribute("src");
      image.dataset.requestedUrl = "";
      image.hidden = true;
      return;
    }
    image.dataset.requestedUrl = url;
    image.onload = () => {
      if (image.dataset.requestedUrl === url) {
        image.hidden = false;
      }
    };
    image.onerror = () => {
      if (image.dataset.requestedUrl === url) {
        image.hidden = true;
      }
    };
    image.src = url;
  }

  function updateAvatarPreview(settings) {
    const active = settings || currentSettings;
    const mode = normalizeAvatarMode(active && active.avatar_mode);
    if (avatarSettingsPreview) {
      avatarSettingsPreview.classList.toggle("photo-mode", mode === "photo");
    }
    const hasCustom = settingsHasCustomAvatar(active);
    if (!hasCustom) {
      setPreviewImage(avatarPreviewIdle, null);
      setPreviewImage(avatarPreviewTyping, null);
      return;
    }
    if (mode === "photo") {
      const url = avatarAssetUrl("idle");
      setPreviewImage(avatarPreviewIdle, url);
      setPreviewImage(avatarPreviewTyping, url);
      return;
    }
    setPreviewImage(avatarPreviewIdle, avatarAssetUrl("idle"));
    setPreviewImage(avatarPreviewTyping, avatarAssetUrl("typing"));
  }

  function applyAvatarAppearance(settings) {
    const active = settings || currentSettings;
    avatarMode = normalizeAvatarMode(active && active.avatar_mode);
    avatarAssetGeneration += 1;
    failedAvatarAssets.clear();
    if (composerAvatar) {
      composerAvatar.classList.toggle(
        "avatar-mode-photo",
        avatarMode === "photo"
      );
      composerAvatar.classList.toggle(
        "avatar-mode-animated",
        avatarMode !== "photo"
      );
    }
    updateAvatarCustomImage(active);
    updateAvatarPreview(active);
  }

  function clearAvatarReplyTimer() {
    if (avatarReplyTimer !== null) {
      clearTimeout(avatarReplyTimer);
      avatarReplyTimer = null;
    }
  }

  function updateAvatarTypingState() {
    if (!composerAvatar || streaming || recording || dictationBusy) {
      return;
    }
    setAvatarState(input.value.trim() ? "typing" : "idle");
  }

  function stripMarkdown(text) {
    if (typeof text !== "string") {
      return "";
    }
    return text
      .replace(/\*\*/g, "")
      .replace(/\*/g, "")
      .replace(/`/g, "")
      .replace(/^#{1,6}\s+/gm, "");
  }

  function scrollToBottom() {
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  function setLlamaStatus(online) {
    llamaStatus.classList.toggle("online", online);
    llamaStatus.classList.toggle("offline", !online);
    llamaStatus.title = "Local llama-server status";
    llamaStatusText.textContent = online
      ? "llama-server online"
      : "llama-server offline";
  }

  function setCloudStatus(model, ready) {
    const online = Boolean(ready);
    const label = model ? `Cloud API: ${model}` : "Cloud API: not configured";
    llamaStatus.classList.toggle("online", online);
    llamaStatus.classList.toggle("offline", !online);
    llamaStatus.title = online
      ? "Cloud API backend configured"
      : "Cloud API backend not configured";
    llamaStatusText.textContent = label;
  }

  function syncNativeWindowTitle(name) {
    try {
      const api = window.pywebview && window.pywebview.api;
      if (api && typeof api.set_title === "function") {
        const result = api.set_title(name);
        if (result && typeof result.catch === "function") {
          result.catch(() => {});
        }
      }
    } catch (_error) {
      // Native title sync is optional; the browser tab title still updates.
    }
  }

  function applyAssistantName(name) {
    const cleaned =
      typeof name === "string" && name.trim() ? name.trim() : "Shrewdy";
    const initial = cleaned.charAt(0).toUpperCase();
    document.title = cleaned;
    syncNativeWindowTitle(cleaned);
    if (assistantNameEl) {
      assistantNameEl.textContent = cleaned;
    }
    if (brandMarkEl) {
      brandMarkEl.textContent = initial;
    }
    if (emptyMarkEl) {
      emptyMarkEl.textContent = initial;
    }
    if (input) {
      input.placeholder = `Ask ${cleaned} anything…`;
      input.setAttribute("aria-label", `Message ${cleaned}`);
    }
    if (emptyHintEl) {
      emptyHintEl.textContent = `Type a message below, or enable Voice Wake-Word to say “${cleaned}”.`;
    }
  }

  function normalizeSetupCompleted(value) {
    if (typeof value === "boolean") {
      return value;
    }
    return ["1", "true", "yes", "on"].includes(
      String(value ?? "").trim().toLowerCase()
    );
  }

  function settingsFromPayload(data, fallback) {
    const base = fallback || {};
    return {
      assistant_name: data.assistant_name || base.assistant_name || "Shrewdy",
      wake_word_model:
        data.wake_word_model || base.wake_word_model || "hey_shrewdy",
      wake_word_threshold:
        data.wake_word_threshold !== undefined
          ? Number(data.wake_word_threshold)
          : (base.wake_word_threshold ?? 0.5),
      model_path:
        data.model_path !== undefined
          ? data.model_path || ""
          : base.model_path || "",
      llama_server_path:
        data.llama_server_path !== undefined
          ? data.llama_server_path || ""
          : base.llama_server_path || "",
      setup_completed:
        data.setup_completed !== undefined
          ? normalizeSetupCompleted(data.setup_completed)
          : Boolean(base.setup_completed),
      window_icon_path:
        data.window_icon_path !== undefined
          ? data.window_icon_path || ""
          : base.window_icon_path || "",
      avatar_mode: normalizeAvatarMode(
        data.avatar_mode !== undefined
          ? data.avatar_mode
          : base.avatar_mode || "animated"
      ),
      avatar_dir:
        data.avatar_dir !== undefined
          ? data.avatar_dir || ""
          : base.avatar_dir || "",
      avatar_idle_path:
        data.avatar_idle_path !== undefined
          ? data.avatar_idle_path || ""
          : base.avatar_idle_path || "",
      avatar_typing_path:
        data.avatar_typing_path !== undefined
          ? data.avatar_typing_path || ""
          : base.avatar_typing_path || "",
      backend_mode: normalizeBackendMode(
        data.backend_mode !== undefined
          ? data.backend_mode
          : base.backend_mode || "local",
      ),
      api_base_url:
        data.api_base_url !== undefined
          ? data.api_base_url || ""
          : base.api_base_url || "",
      api_key:
        data.api_key !== undefined ? data.api_key || "" : base.api_key || "",
      api_model:
        data.api_model !== undefined
          ? data.api_model || ""
          : base.api_model || "",
    };
  }

  function populateSettingsForm(settings) {
    if (!settings) {
      return;
    }
    if (settingAssistantName) {
      settingAssistantName.value = settings.assistant_name || "Shrewdy";
    }
    if (settingBackendMode) {
      settingBackendMode.value = normalizeBackendMode(settings.backend_mode);
    }
    if (settingProviderPreset) {
      settingProviderPreset.value = detectProviderPreset(settings.api_base_url);
    }
    if (settingApiBaseUrl) {
      settingApiBaseUrl.value = settings.api_base_url || "";
    }
    if (settingApiKey) {
      settingApiKey.value = "";
    }
    if (settingApiModel) {
      settingApiModel.value = settings.api_model || "";
    }
    updateApiKeyPlaceholder(settings);
    updateBackendFields();
    if (settingModelPath) {
      settingModelPath.value = settings.model_path || "";
    }
    if (settingLlamaServerPath) {
      settingLlamaServerPath.value = settings.llama_server_path || "";
    }
    if (settingWakeWordModel) {
      settingWakeWordModel.value = settings.wake_word_model || "hey_shrewdy";
    }
    if (settingWakeWordThreshold) {
      const threshold = Number(settings.wake_word_threshold);
      settingWakeWordThreshold.value = Number.isFinite(threshold)
        ? String(threshold)
        : "0.5";
    }
    if (settingWindowIconPath) {
      settingWindowIconPath.value = settings.window_icon_path || "";
    }
    if (settingAvatarMode) {
      settingAvatarMode.value = normalizeAvatarMode(settings.avatar_mode);
    }
    if (settingAvatarDir) {
      settingAvatarDir.value = settings.avatar_dir || "";
    }
    if (settingAvatarIdlePath) {
      settingAvatarIdlePath.value = settings.avatar_idle_path || "";
    }
    if (settingAvatarTypingPath) {
      settingAvatarTypingPath.value = settings.avatar_typing_path || "";
    }
    applyAvatarAppearance(settings);
  }

  function populateSetupForm(settings) {
    if (!settings) {
      return;
    }
    if (setupAssistantName) {
      setupAssistantName.value = settings.assistant_name || "Shrewdy";
    }
    if (setupModelPath) {
      setupModelPath.value = settings.model_path || "";
    }
    if (setupLlamaServerPath) {
      setupLlamaServerPath.value = settings.llama_server_path || "";
    }
    if (setupWakeWordModel) {
      setupWakeWordModel.value = settings.wake_word_model || "hey_shrewdy";
    }
  }

  function showSettingsError(message) {
    if (!settingsError) {
      return;
    }
    settingsError.textContent = message || "";
    settingsError.hidden = !message;
  }

  function showSettingsNotice(message) {
    if (!settingsNotice) {
      return;
    }
    settingsNotice.textContent = message || "";
    settingsNotice.hidden = !message;
  }

  function showSetupError(message) {
    if (!setupError) {
      return;
    }
    setupError.textContent = message || "";
    setupError.hidden = !message;
  }

  function showSetupNotice(message) {
    if (!setupNotice) {
      return;
    }
    setupNotice.textContent = message || "";
    setupNotice.hidden = !message;
  }

  function setSettingsOpen(open) {
    settingsOpen = Boolean(open);
    if (!settingsModal) {
      return;
    }
    settingsModal.hidden = !settingsOpen;
    if (settingsToggle) {
      settingsToggle.setAttribute("aria-expanded", String(settingsOpen));
    }
    if (settingsOpen) {
      showSettingsError("");
      showSettingsNotice("");
      populateSettingsForm(currentSettings);
      if (settingAssistantName) {
        settingAssistantName.focus();
      }
    }
  }

  function setSetupOpen(open) {
    setupOpen = Boolean(open);
    if (!setupModal) {
      return;
    }
    setupModal.hidden = !setupOpen;
    if (setupOpen) {
      showSetupError("");
      showSetupNotice("");
      populateSetupForm(currentSettings);
    }
  }

  async function fetchSettings() {
    try {
      const response = await fetch("/api/settings", { cache: "no-store" });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      currentSettings = settingsFromPayload(data, currentSettings);
      applyAssistantName(currentSettings.assistant_name);
      populateSettingsForm(currentSettings);
      populateSetupForm(currentSettings);
      if (!currentSettings.setup_completed) {
        setSetupOpen(true);
      }
    } catch (_error) {
      applyAssistantName(currentSettings.assistant_name);
    }
  }

  async function browseForFile(filterType) {
    const response = await fetch("/api/browse-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: filterType }),
    });
    if (!response.ok) {
      throw new Error(await readErrorDetail(response));
    }
    const data = await response.json();
    if (data && typeof data === "object") {
      return data.path || null;
    }
    return data || null;
  }

  async function handleBrowseClick(button) {
    const targetId = button.dataset.browseTarget;
    const filterType = button.dataset.browseType || "gguf";
    const target = targetId ? document.getElementById(targetId) : null;
    if (!target) {
      return;
    }
    const inSetup = Boolean(setupForm && setupForm.contains(button));
    if (inSetup) {
      showSetupError("");
    } else {
      showSettingsError("");
    }
    button.disabled = true;
    try {
      const selected = await browseForFile(filterType);
      if (selected) {
        target.value = selected;
      }
    } catch (error) {
      const message = error.message || String(error);
      if (inSetup) {
        showSetupError(message);
      } else {
        showSettingsError(message);
      }
    } finally {
      button.disabled = false;
    }
  }

  async function saveSettings(event) {
    if (event) {
      event.preventDefault();
    }
    if (!settingsForm) {
      return;
    }
    const assistantName = (settingAssistantName?.value || "").trim();
    const backendModeValue = normalizeBackendMode(settingBackendMode?.value);
    const apiBaseUrl = (settingApiBaseUrl?.value || "").trim();
    const apiModel = (settingApiModel?.value || "").trim();
    const apiKeyValue = (settingApiKey?.value || "").trim();
    const modelPath = (settingModelPath?.value || "").trim();
    const llamaServerPath = (settingLlamaServerPath?.value || "").trim();
    const wakeWordModel = (settingWakeWordModel?.value || "").trim();
    const windowIconPath = (settingWindowIconPath?.value || "").trim();
    const avatarModeValue = normalizeAvatarMode(settingAvatarMode?.value);
    const avatarDir = (settingAvatarDir?.value || "").trim();
    const avatarIdlePath = (settingAvatarIdlePath?.value || "").trim();
    const avatarTypingPath = (settingAvatarTypingPath?.value || "").trim();
    const rawThreshold = settingWakeWordThreshold?.value;
    const wakeWordThreshold =
      rawThreshold === undefined || rawThreshold === ""
        ? NaN
        : Number(rawThreshold);
    showSettingsError("");
    showSettingsNotice("");
    if (settingsSave) {
      settingsSave.disabled = true;
    }
    const settingsPayload = {
      assistant_name: assistantName,
      backend_mode: backendModeValue,
      api_base_url: apiBaseUrl,
      api_model: apiModel,
      model_path: modelPath,
      llama_server_path: llamaServerPath,
      wake_word_model: wakeWordModel,
      wake_word_threshold: wakeWordThreshold,
      window_icon_path: windowIconPath,
      avatar_mode: avatarModeValue,
      avatar_dir: avatarDir,
      avatar_idle_path: avatarIdlePath,
      avatar_typing_path: avatarTypingPath,
    };
    if (apiKeyValue && !/^[*•]+$/.test(apiKeyValue)) {
      settingsPayload.api_key = apiKeyValue;
    }
    try {
      const response = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(settingsPayload),
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      currentSettings = settingsFromPayload(data, {
        ...currentSettings,
        assistant_name: assistantName,
        backend_mode: backendModeValue,
        api_base_url: apiBaseUrl,
        api_model: apiModel,
        model_path: modelPath,
        llama_server_path: llamaServerPath,
        wake_word_model: wakeWordModel,
        wake_word_threshold: wakeWordThreshold,
        window_icon_path: windowIconPath,
        avatar_mode: avatarModeValue,
        avatar_dir: avatarDir,
        avatar_idle_path: avatarIdlePath,
        avatar_typing_path: avatarTypingPath,
      });
      applyAssistantName(currentSettings.assistant_name);
      populateSettingsForm(currentSettings);
      populateSetupForm(currentSettings);
      fetchHealth();
      if (data.restart_required) {
        showSettingsNotice(
          "Settings saved. Restart Shrewdy to apply the new model or llama-server path."
        );
      } else {
        setSettingsOpen(false);
      }
    } catch (error) {
      showSettingsError(error.message || String(error));
    } finally {
      if (settingsSave) {
        settingsSave.disabled = false;
      }
    }
  }

  async function saveSetup(event) {
    if (event) {
      event.preventDefault();
    }
    if (!setupForm) {
      return;
    }
    const assistantName = (setupAssistantName?.value || "").trim();
    const modelPath = (setupModelPath?.value || "").trim();
    const llamaServerPath = (setupLlamaServerPath?.value || "").trim();
    const wakeWordModel = (setupWakeWordModel?.value || "").trim();
    showSetupError("");
    showSetupNotice("");
    if (setupSave) {
      setupSave.disabled = true;
    }
    try {
      const response = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          assistant_name: assistantName || "Shrewdy",
          model_path: modelPath,
          llama_server_path: llamaServerPath,
          wake_word_model: wakeWordModel || "hey_shrewdy",
          setup_completed: true,
        }),
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      currentSettings = settingsFromPayload(data, {
        ...currentSettings,
        assistant_name: assistantName || "Shrewdy",
        model_path: modelPath,
        llama_server_path: llamaServerPath,
        wake_word_model: wakeWordModel || "hey_shrewdy",
        setup_completed: true,
      });
      applyAssistantName(currentSettings.assistant_name);
      populateSettingsForm(currentSettings);
      setSetupOpen(false);
    } catch (error) {
      showSetupError(error.message || String(error));
    } finally {
      if (setupSave) {
        setupSave.disabled = false;
      }
    }
  }

  async function configureSetupLater() {
    showSetupError("");
    if (setupLater) {
      setupLater.disabled = true;
    }
    try {
      const response = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ setup_completed: true }),
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      currentSettings = settingsFromPayload(data, {
        ...currentSettings,
        setup_completed: true,
      });
      populateSettingsForm(currentSettings);
      setSetupOpen(false);
    } catch (error) {
      showSetupError(error.message || String(error));
    } finally {
      if (setupLater) {
        setupLater.disabled = false;
      }
    }
  }

  function setVoiceStatus(active, error) {
    voiceActive = Boolean(active);
    voiceToggle.classList.toggle("active", voiceActive);
    voiceToggle.setAttribute("aria-pressed", String(voiceActive));
    voiceLabel.textContent = voiceActive
      ? "Voice Wake-Word: ON"
      : "Voice Wake-Word";
    voiceToggle.title = error
      ? `Voice error: ${error}`
      : "Toggle background wake-word listener";
  }

  function addMessage(role, text, options) {
    if (emptyState && emptyState.parentNode) {
      emptyState.remove();
    }
    const row = document.createElement("div");
    row.className = `message-row ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    const content = document.createElement("p");
    content.className = "message-content";
    content.textContent = text || "";
    bubble.appendChild(content);
    if (options && options.attachments && options.attachments.length) {
      const attachments = document.createElement("div");
      attachments.className = "message-attachments";
      for (const filename of options.attachments) {
        const chip = document.createElement("span");
        chip.className = "attachment-chip";
        chip.textContent = filename;
        attachments.appendChild(chip);
      }
      bubble.appendChild(attachments);
    }
    let toolLogsEl = null;
    if (options && options.toolLogs) {
      toolLogsEl = document.createElement("div");
      toolLogsEl.className = "tool-logs";
      toolLogsEl.hidden = true;
      bubble.appendChild(toolLogsEl);
    }
    row.appendChild(bubble);
    let meta = null;
    if (role === "assistant") {
      meta = document.createElement("div");
      meta.className = "message-meta";
      meta.hidden = true;
      row.appendChild(meta);
    }
    chatEl.appendChild(row);
    scrollToBottom();
    return {
      row,
      bubble,
      content,
      meta,
      thoughtBadge: null,
      metricsPill: null,
      timingDetails: null,
      toolLogs: [],
      toolLogsEl,
    };
  }

  function updateMessageMetaVisibility(message) {
    if (!message || !message.meta) {
      return;
    }
    message.meta.hidden = message.meta.childElementCount === 0;
  }

  function setMessageThinking(message, thinking) {
    if (!message || !message.meta) {
      return;
    }
    if (!thinking) {
      if (message.thoughtBadge) {
        message.thoughtBadge.remove();
        message.thoughtBadge = null;
      }
      updateMessageMetaVisibility(message);
      return;
    }
    if (!message.thoughtBadge) {
      const badge = document.createElement("span");
      badge.className = "thought-badge";
      badge.textContent = "Thought";
      badge.title = "Thinking mode was active for this reply";
      message.meta.appendChild(badge);
      message.thoughtBadge = badge;
    }
    updateMessageMetaVisibility(message);
  }

  function formatTimingMetric(timings, tokensKey, msKey, rateKey) {
    const parts = [];
    const tokens = Number(timings[tokensKey]);
    parts.push(
      Number.isFinite(tokens) && tokens >= 0
        ? `${Math.round(tokens)} tokens`
        : "— tokens",
    );
    const ms = Number(timings[msKey]);
    parts.push(
      Number.isFinite(ms) && ms >= 0 ? `${ms.toFixed(1)} ms` : "— ms",
    );
    const rate = Number(timings[rateKey]);
    parts.push(
      Number.isFinite(rate) && rate >= 0
        ? `${rate.toFixed(1)} tok/s`
        : "— tok/s",
    );
    return parts.join(" · ");
  }

  function setMessageTimingBreakdown(message, timings) {
    if (
      !message ||
      !message.meta ||
      !timings ||
      typeof timings !== "object"
    ) {
      return;
    }
    let details = message.timingDetails;
    if (!details || !details.isConnected) {
      details = document.createElement("details");
      details.className = "message-timings";
      details.open = false;
      const summary = document.createElement("summary");
      summary.className = "timings-toggle";
      summary.textContent = "Timings";
      summary.title = "Show prompt, output, and total turn timing breakdown";
      details.appendChild(summary);
      const breakdown = document.createElement("div");
      breakdown.className = "timing-breakdown";
      details.appendChild(breakdown);
      message.meta.appendChild(details);
      message.timingDetails = details;
    }
    const breakdown = details.querySelector(".timing-breakdown");
    if (!breakdown) {
      return;
    }
    breakdown.innerHTML = "";
    const totalSeconds = Number(timings.total_seconds);
    const totalText =
      Number.isFinite(totalSeconds) && totalSeconds >= 0
        ? `${totalSeconds.toFixed(2)} s`
        : "— s";
    const rows = [
      [
        "Prompt eval",
        formatTimingMetric(
          timings,
          "prompt_n",
          "prompt_ms",
          "prompt_per_second",
        ),
      ],
      [
        "Output eval",
        formatTimingMetric(
          timings,
          "predicted_n",
          "predicted_ms",
          "predicted_per_second",
        ),
      ],
      ["Total turn", totalText],
    ];
    for (const [label, value] of rows) {
      const row = document.createElement("div");
      row.className = "timing-row";
      const labelEl = document.createElement("span");
      labelEl.className = "timing-label";
      labelEl.textContent = label;
      const valueEl = document.createElement("span");
      valueEl.className = "timing-value";
      valueEl.textContent = value;
      row.appendChild(labelEl);
      row.appendChild(valueEl);
      breakdown.appendChild(row);
    }
    updateMessageMetaVisibility(message);
  }

  function setMessageMetrics(message, metrics) {
    if (!message || !message.meta || !metrics) {
      return;
    }
    const tokS = Number(metrics.tok_s);
    const tokenCountRaw = Number(metrics.tokens);
    const parts = [];
    if (Number.isFinite(tokS) && tokS > 0) {
      parts.push(`${tokS.toFixed(1)} tok/s`);
    }
    if (Number.isFinite(tokenCountRaw) && tokenCountRaw > 0) {
      const tokens = Math.round(tokenCountRaw);
      parts.push(tokens === 1 ? "1 token" : `${tokens} tokens`);
    }
    if (parts.length) {
      if (!message.metricsPill) {
        const pill = document.createElement("span");
        pill.className = "message-metrics";
        message.meta.appendChild(pill);
        message.metricsPill = pill;
      }
      message.metricsPill.textContent = parts.join(" · ");
    }
    if (metrics.timings && typeof metrics.timings === "object") {
      setMessageTimingBreakdown(message, metrics.timings);
    }
    if (parts.length || message.timingDetails) {
      updateMessageMetaVisibility(message);
    }
  }

  function addToolLog(message, toolText) {
    if (
      !message ||
      !message.bubble ||
      typeof toolText !== "string" ||
      !toolText
    ) {
      return;
    }
    if (!Array.isArray(message.toolLogs)) {
      message.toolLogs = [];
    }
    message.toolLogs.push(toolText);
    let logs = message.toolLogsEl;
    if (!logs || !logs.isConnected) {
      logs = message.bubble.querySelector(".tool-logs");
      if (!logs) {
        logs = document.createElement("div");
        logs.className = "tool-logs";
        message.bubble.appendChild(logs);
      }
      message.toolLogsEl = logs;
    }
    logs.hidden = false;
    const chip = document.createElement("span");
    chip.className = "tool-chip";
    chip.textContent = toolText;
    logs.appendChild(chip);
    scrollToBottom();
  }

  function reminderToolName(toolText) {
    if (typeof toolText !== "string") {
      return "";
    }
    const match = /^\[tool:\s*([^\]]+)\]/.exec(toolText.trim());
    return match ? match[1].trim() : "";
  }

  function toolRequiresReminderRefresh(toolText) {
    return REMINDER_MUTATING_TOOLS.has(reminderToolName(toolText));
  }

  async function fetchHealth() {
    try {
      const response = await fetch("/health", { cache: "no-store" });
      if (!response.ok) {
        throw new Error("health check failed");
      }
      const data = await response.json();
      if (data.backend_mode === "cloud") {
        setCloudStatus(data.api_model || "", Boolean(data.cloud_ready));
      } else {
        const reachable = Boolean(
          data.llama_reachable ??
            (typeof data.llama_server === "boolean"
              ? data.llama_server
              : data.llama_server === "online")
        );
        setLlamaStatus(reachable);
      }
      if (typeof data.voice_active === "boolean" && !voiceActive) {
        setVoiceStatus(data.voice_active, null);
      }
    } catch (_error) {
      if (normalizeBackendMode(currentSettings.backend_mode) === "cloud") {
        setCloudStatus(currentSettings.api_model || "", false);
      } else {
        setLlamaStatus(false);
      }
    }
  }

  async function fetchVoiceStatus() {
    try {
      const response = await fetch("/voice/status", { cache: "no-store" });
      if (!response.ok) {
        return;
      }
      const data = await response.json();
      const active = Boolean(data.active ?? data.enabled ?? data.running);
      setVoiceStatus(active, data.error || null);
    } catch (_error) {
      // Keep the current indicator if the server is briefly unreachable.
    }
  }

  async function toggleVoice() {
    voiceToggle.disabled = true;
    try {
      const response = await fetch("/voice/toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await response.json();
      const active = Boolean(data.active ?? data.enabled ?? data.running);
      setVoiceStatus(active, data.error || null);
      if (data.error) {
        addMessage("assistant", `Voice error: ${data.error}`);
      }
    } catch (error) {
      setVoiceStatus(false, String(error));
    } finally {
      voiceToggle.disabled = false;
    }
  }

  function reminderStateFor(reminder, completedOverride) {
    const completed =
      completedOverride !== undefined
        ? Boolean(completedOverride)
        : Boolean(
            reminder.completed ||
              reminder.status === "completed" ||
              reminder.completed_at,
          );
    if (completed) {
      return "completed";
    }
    const dueTime = reminder.due_at ? Date.parse(reminder.due_at) : Number.NaN;
    const overdue = Boolean(
      reminder.overdue ||
        reminder.status === "overdue" ||
        reminder.status === "missed" ||
        reminder.db_status === "missed" ||
        (Number.isFinite(dueTime) && dueTime <= Date.now()),
    );
    return overdue ? "overdue" : "pending";
  }

  function applyReminderCardState(card, state) {
    if (!card) {
      return;
    }
    const nextState = ["pending", "overdue", "completed"].includes(state)
      ? state
      : "pending";
    card.classList.remove("pending", "overdue", "completed");
    card.classList.add(nextState);
    card.dataset.state = nextState;
    const dot = card.querySelector(".reminder-status-dot");
    if (dot) {
      dot.classList.remove("pending", "overdue", "completed");
      dot.classList.add(nextState);
    }
    const checkbox = card.querySelector(".reminder-checkbox");
    if (checkbox) {
      checkbox.checked = nextState === "completed";
    }
  }

  async function toggleReminderCompleted(reminder, checkbox) {
    const completed = Boolean(checkbox.checked);
    const card = checkbox.closest(".reminder-card");
    applyReminderCardState(
      card,
      completed ? "completed" : reminderStateFor(reminder, false),
    );
    checkbox.disabled = true;
    try {
      const response = await fetch(
        `/reminders/${encodeURIComponent(reminder.id)}/complete`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ completed }),
        },
      );
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      await fetchReminders();
    } catch (_error) {
      if (card) {
        applyReminderCardState(card, reminderStateFor(reminder));
      }
      await fetchReminders();
    } finally {
      checkbox.disabled = false;
    }
  }

  function renderReminders(reminders) {
    remindersList.innerHTML = "";
    remindersCount.textContent = String(reminders.length);
    if (!reminders.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "No reminders, sir.";
      remindersList.appendChild(empty);
      return;
    }
    for (const reminder of reminders) {
      const state = reminderStateFor(reminder);
      const card = document.createElement("div");
      card.className = `reminder-card ${state}`;
      card.dataset.state = state;
      card.dataset.reminderId = String(reminder.id);

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.className = "reminder-checkbox";
      checkbox.checked = state === "completed";
      checkbox.setAttribute(
        "aria-label",
        state === "completed"
          ? `Mark reminder "${reminder.message || ""}" as not completed`
          : `Mark reminder "${reminder.message || ""}" as completed`,
      );
      checkbox.addEventListener("change", () =>
        toggleReminderCompleted(reminder, checkbox),
      );

      const dot = document.createElement("span");
      dot.className = `reminder-status-dot ${state}`;
      dot.setAttribute("aria-hidden", "true");

      const body = document.createElement("div");
      body.className = "reminder-card-body";
      const message = document.createElement("p");
      message.className = "reminder-message";
      message.textContent = reminder.message || "";
      const time = document.createElement("time");
      time.textContent = reminder.due_at || "";
      body.appendChild(message);
      body.appendChild(time);

      card.appendChild(checkbox);
      card.appendChild(dot);
      card.appendChild(body);
      remindersList.appendChild(card);
    }
  }

  async function fetchReminders() {
    try {
      const response = await fetch("/reminders", { cache: "no-store" });
      if (!response.ok) {
        throw new Error("could not load reminders");
      }
      const data = await response.json();
      const reminders = Array.isArray(data)
        ? data
        : Array.isArray(data.reminders)
          ? data.reminders
          : [];
      renderReminders(reminders);
    } catch (error) {
      remindersList.innerHTML = "";
      const problem = document.createElement("p");
      problem.className = "muted";
      problem.textContent = `Could not load reminders: ${error}`;
      remindersList.appendChild(problem);
    }
  }

  function setRemindersOpen(open) {
    remindersOpen = Boolean(open);
    remindersDrawer.classList.toggle("collapsed", !remindersOpen);
    remindersDrawer.setAttribute("aria-hidden", String(!remindersOpen));
    remindersToggle.setAttribute("aria-expanded", String(remindersOpen));
    if (remindersOpen) {
      fetchReminders();
    }
  }

  function parseSseBlock(block) {
    const dataLines = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());
    if (!dataLines.length) {
      return null;
    }
    const raw = dataLines.join("\n");
    try {
      return JSON.parse(raw);
    } catch (_error) {
      return null;
    }
  }

  function renderAttachmentPreview() {
    attachmentPreview.innerHTML = "";
    if (!pendingFiles.length) {
      attachmentPreview.hidden = true;
      return;
    }
    attachmentPreview.hidden = false;
    for (const item of pendingFiles) {
      const chip = document.createElement("div");
      chip.className = "attachment-preview-chip";

      if (item.url) {
        const image = document.createElement("img");
        image.src = item.url;
        image.alt = item.file.name;
        chip.appendChild(image);
      } else {
        const badge = document.createElement("span");
        badge.className = "attachment-file-icon";
        const extension = item.file.name.includes(".")
          ? item.file.name.split(".").pop().slice(0, 4).toUpperCase()
          : "FILE";
        badge.textContent = extension;
        chip.appendChild(badge);
      }

      const name = document.createElement("span");
      name.className = "attachment-name";
      name.textContent = item.file.name;
      chip.appendChild(name);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "attachment-remove";
      remove.setAttribute("aria-label", `Remove ${item.file.name}`);
      remove.textContent = "×";
      remove.addEventListener("click", () => removePendingFile(item.id));
      chip.appendChild(remove);

      attachmentPreview.appendChild(chip);
    }
  }

  function addPendingFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (!incoming.length) {
      return;
    }
    for (const file of incoming) {
      const isImage = Boolean(file.type && file.type.startsWith("image/"));
      const id = ++nextFileId;
      pendingFiles.push({
        id,
        file,
        url: isImage ? URL.createObjectURL(file) : null,
      });
    }
    renderAttachmentPreview();
  }

  function removePendingFile(id) {
    const index = pendingFiles.findIndex((item) => item.id === id);
    if (index === -1) {
      return;
    }
    const [removed] = pendingFiles.splice(index, 1);
    if (removed.url) {
      URL.revokeObjectURL(removed.url);
    }
    renderAttachmentPreview();
  }

  function clearPendingFiles() {
    for (const item of pendingFiles) {
      if (item.url) {
        URL.revokeObjectURL(item.url);
      }
    }
    pendingFiles = [];
    renderAttachmentPreview();
  }

  async function readErrorDetail(response) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body && body.detail) {
        if (Array.isArray(body.detail)) {
          detail = body.detail
            .map((item) => {
              if (typeof item === "string") {
                return item;
              }
              if (item && typeof item.msg === "string") {
                return item.msg;
              }
              return JSON.stringify(item);
            })
            .join("; ");
        } else {
          detail = String(body.detail);
        }
      }
    } catch (_error) {
      // Keep the HTTP status message.
    }
    return detail;
  }

  async function sendMessage() {
    if (streaming || dictationBusy) {
      return;
    }
    if (recording) {
      await stopDictation(true);
      return;
    }
    const messageText = input.value.trim();
    const files = pendingFiles.map((item) => item.file);
    if (!messageText && !files.length) {
      return;
    }
    // Clear the composer attachment chips immediately on Send.
    clearPendingFiles();
    clearAvatarReplyTimer();
    const thinkModeForTurn = thinkMode;
    const thinkPayload = thinkPayloadForMode(thinkModeForTurn);
    if (thinkModeForTurn !== "auto") {
      setThinkMode("auto");
    }
    streaming = true;
    sendButton.disabled = true;
    micButton.disabled = true;
    input.value = "";
    resizeInput();
    setAvatarState("thinking");

    const usedUpload = files.length > 0;
    const displayMessage =
      messageText || (files.length ? "Please review the attached file(s)." : "");
    addMessage("user", displayMessage, {
      attachments: files.map((file) => file.name),
    });
    const assistant = addMessage("assistant", "", { toolLogs: true });
    assistant.bubble.classList.add("streaming");
    let completed = false;
    let receivedText = false;
    let replied = false;
    let remindersChanged = false;

    function handleToolEvent(toolText) {
      if (typeof toolText !== "string" || !toolText) {
        return;
      }
      addToolLog(assistant, toolText);
      if (toolRequiresReminderRefresh(toolText)) {
        remindersChanged = true;
        fetchReminders();
      }
    }

    try {
      if (files.length) {
        const form = new FormData();
        form.append("message", messageText);
        form.append("think", thinkModeForTurn);
        for (const file of files) {
          form.append("files", file, file.name);
        }
        const response = await fetch("/chat/upload", {
          method: "POST",
          body: form,
        });
        if (!response.ok) {
          throw new Error(await readErrorDetail(response));
        }
        const data = await response.json();
        const toolEvents = Array.isArray(data.tools) ? data.tools : [];
        for (const toolText of toolEvents) {
          handleToolEvent(toolText);
        }
        const reply = stripMarkdown(data.reply || "");
        assistant.content.textContent = reply || "Done.";
        if (data.meta) {
          setMessageThinking(assistant, data.meta.thinking === true);
        }
        if (data.metrics) {
          setMessageMetrics(assistant, data.metrics);
        }
        assistant.bubble.classList.remove("streaming");
        replied = true;
        setAvatarState("replying");
        scrollToBottom();
      } else {
        const response = await fetch("/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: messageText,
            think: thinkPayload,
          }),
        });

        if (!response.ok || !response.body) {
          throw new Error(await readErrorDetail(response));
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) {
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          let boundary = buffer.indexOf("\n\n");
          while (boundary !== -1) {
            const block = buffer.slice(0, boundary);
            buffer = buffer.slice(boundary + 2);
            boundary = buffer.indexOf("\n\n");
            const event = parseSseBlock(block);
            if (!event) {
              continue;
            }
            if (event.type === "meta") {
              setMessageThinking(assistant, event.thinking === true);
            }
            if (event.type === "metrics") {
              setMessageMetrics(assistant, event);
            }
            if (typeof event.token === "string" && event.token) {
              receivedText = true;
              replied = true;
              if (avatarState === "thinking") {
                setAvatarState("replying");
              }
              assistant.content.textContent += stripMarkdown(event.token);
              scrollToBottom();
            }
            if (typeof event.tool === "string" && event.tool) {
              handleToolEvent(event.tool);
            }
            if (event.done) {
              completed = true;
              if (typeof event.reply === "string" && event.reply) {
                if (!receivedText) {
                  assistant.content.textContent = stripMarkdown(event.reply);
                }
              }
              if (event.error) {
                assistant.bubble.classList.add("error");
                assistant.content.textContent = `Error: ${event.error}`;
              }
              assistant.bubble.classList.remove("streaming");
              scrollToBottom();
            }
          }
        }

        if (!completed) {
          if (!assistant.content.textContent) {
            assistant.bubble.classList.add("error");
            assistant.content.textContent = "Error: connection closed before completion.";
          }
          assistant.bubble.classList.remove("streaming");
        }
      }
    } catch (error) {
      assistant.bubble.classList.add("error");
      assistant.bubble.classList.remove("streaming");
      assistant.content.textContent = `Error: ${error.message || error}`;
      scrollToBottom();
    } finally {
      assistant.bubble.classList.remove("streaming");
      streaming = false;
      sendButton.disabled = false;
      micButton.disabled = false;
      if (remindersChanged) {
        fetchReminders();
      }
      if (usedUpload && replied) {
        setAvatarState("replying");
        avatarReplyTimer = setTimeout(() => {
          avatarReplyTimer = null;
          updateAvatarTypingState();
        }, 700);
      } else {
        updateAvatarTypingState();
      }
      input.focus();
    }
  }

  function setRecordingUi(state) {
    micButton.classList.toggle("active", state !== "idle");
    micButton.classList.toggle("listening", state === "listening");
    micButton.classList.toggle("transcribing", state === "transcribing");
    micButton.setAttribute("aria-pressed", String(state === "listening"));
    if (state === "idle") {
      voiceStatus.hidden = true;
      voiceStatus.textContent = "";
      micButton.title = "Start dictation";
      micButton.setAttribute("aria-label", "Start dictation");
      updateAvatarTypingState();
      return;
    }
    if (state === "listening") {
      const label = "Recording... click mic to stop";
      voiceStatus.hidden = false;
      voiceStatus.textContent = label;
      micButton.title = label;
      micButton.setAttribute("aria-label", "Stop recording");
      setAvatarState("listening");
      return;
    }
    const label = "Transcribing...";
    voiceStatus.hidden = false;
    voiceStatus.textContent = label;
    micButton.title = label;
    micButton.setAttribute("aria-label", label);
    setAvatarState("thinking");
  }

  async function startDictation() {
    if (recording || dictationBusy || streaming) {
      return;
    }
    dictationBusy = true;
    micButton.disabled = true;
    try {
      const response = await fetch("/voice/dictate/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      recording = Boolean(data.recording ?? true);
      setRecordingUi(recording ? "listening" : "idle");
    } catch (error) {
      recording = false;
      setRecordingUi("idle");
      const failure = addMessage(
        "assistant",
        `Voice error: ${error.message || error}`
      );
      failure.bubble.classList.add("error");
    } finally {
      dictationBusy = false;
      micButton.disabled = false;
    }
  }

  async function stopDictation(autoSend) {
    if (!recording || dictationBusy) {
      return;
    }
    dictationBusy = true;
    micButton.disabled = true;
    sendButton.disabled = true;
    setRecordingUi("transcribing");
    let transcript = "";
    let failed = false;
    try {
      const response = await fetch("/voice/dictate/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      transcript = (data.transcript || "").trim();
      if (transcript) {
        const existing = input.value;
        if (existing.trim()) {
          input.value = `${existing.replace(/\s+$/, "")} ${transcript}`;
        } else {
          input.value = transcript;
        }
        resizeInput();
      }
    } catch (error) {
      failed = true;
      const failure = addMessage(
        "assistant",
        `Voice error: ${error.message || error}`
      );
      failure.bubble.classList.add("error");
    } finally {
      recording = false;
      dictationBusy = false;
      setRecordingUi("idle");
      micButton.disabled = false;
      sendButton.disabled = false;
      input.focus();
    }
    if (!failed && autoSend) {
      await sendMessage();
    }
  }

  function toggleDictation() {
    if (dictationBusy || streaming) {
      return;
    }
    if (recording) {
      stopDictation(false);
    } else {
      startDictation();
    }
  }

  function resizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
  }

  function applyThinkModeUi() {
    if (!thinkToggle) {
      return;
    }
    const ui = THINK_MODE_UI[thinkMode] || THINK_MODE_UI.auto;
    thinkToggle.textContent = ui.label;
    thinkToggle.title = ui.title;
    thinkToggle.setAttribute("aria-label", ui.title);
    thinkToggle.setAttribute("aria-pressed", ui.pressed);
    thinkToggle.dataset.mode = thinkMode;
    for (const mode of THINK_MODES) {
      thinkToggle.classList.toggle(`mode-${mode}`, mode === thinkMode);
    }
    thinkToggle.classList.toggle("active", thinkMode === "on");
  }

  function setThinkMode(mode) {
    thinkMode = THINK_MODES.includes(mode) ? mode : "auto";
    applyThinkModeUi();
  }

  function thinkPayloadForMode(mode) {
    if (mode === "on") {
      return true;
    }
    if (mode === "off") {
      return false;
    }
    return null;
  }

  thinkToggle.addEventListener("click", () => {
    const index = THINK_MODES.indexOf(thinkMode);
    setThinkMode(THINK_MODES[(index + 1) % THINK_MODES.length]);
  });
  applyThinkModeUi();

  voiceToggle.addEventListener("click", toggleVoice);
  remindersToggle.addEventListener("click", () =>
    setRemindersOpen(!remindersOpen)
  );
  remindersClose.addEventListener("click", () => setRemindersOpen(false));
  remindersRefresh.addEventListener("click", fetchReminders);

  if (settingsToggle) {
    settingsToggle.addEventListener("click", () =>
      setSettingsOpen(!settingsOpen)
    );
  }
  if (settingsClose) {
    settingsClose.addEventListener("click", () => setSettingsOpen(false));
  }
  if (settingsCancel) {
    settingsCancel.addEventListener("click", () => setSettingsOpen(false));
  }
  if (settingsBackdrop) {
    settingsBackdrop.addEventListener("click", () => setSettingsOpen(false));
  }
  if (settingsForm) {
    settingsForm.addEventListener("submit", saveSettings);
  }
  if (settingAvatarMode) {
    settingAvatarMode.addEventListener("change", () => {
      const previewSettings = {
        ...currentSettings,
        avatar_mode: normalizeAvatarMode(settingAvatarMode.value),
      };
      applyAvatarAppearance(previewSettings);
    });
  }
  if (settingBackendMode) {
    settingBackendMode.addEventListener("change", updateBackendFields);
  }
  if (settingProviderPreset) {
    settingProviderPreset.addEventListener("change", () => {
      const preset = settingProviderPreset.value;
      const presetUrl = PROVIDER_PRESET_BASE_URLS[preset];
      if (settingApiBaseUrl && preset !== "custom" && presetUrl) {
        settingApiBaseUrl.value = presetUrl;
      }
    });
  }
  if (setupForm) {
    setupForm.addEventListener("submit", saveSetup);
  }
  if (setupLater) {
    setupLater.addEventListener("click", configureSetupLater);
  }
  for (const button of document.querySelectorAll("[data-browse-target]")) {
    button.addEventListener("click", () => handleBrowseClick(button));
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && settingsOpen) {
      setSettingsOpen(false);
    }
  });

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });

  attachButton.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    addPendingFiles(fileInput.files);
    fileInput.value = "";
  });
  micButton.addEventListener("click", toggleDictation);

  input.addEventListener("input", () => {
    resizeInput();
    updateAvatarTypingState();
  });
  input.addEventListener("focus", updateAvatarTypingState);
  input.addEventListener("blur", updateAvatarTypingState);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  window.addEventListener("pywebviewready", () =>
    applyAssistantName(currentSettings.assistant_name)
  );
  fetchSettings();
  fetchHealth();
  fetchVoiceStatus();
  fetchReminders();
  setInterval(() => {
    fetchHealth();
    fetchVoiceStatus();
  }, 5000);
})();
