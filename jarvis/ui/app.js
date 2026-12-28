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
  const settingModelPath = document.getElementById("setting-model-path");
  const settingLlamaServerPath = document.getElementById(
    "setting-llama-server-path"
  );
  const settingWakeWordModel = document.getElementById("setting-wake-word-model");
  const settingWakeWordThreshold = document.getElementById(
    "setting-wake-word-threshold"
  );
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

  let thinkEnabled = false;
  let streaming = false;
  let recording = false;
  let dictationBusy = false;
  let voiceActive = false;
  let remindersOpen = false;
  let settingsOpen = false;
  let setupOpen = false;
  let currentSettings = {
    assistant_name: "Jarvis",
    wake_word_model: "hey_jarvis",
    wake_word_threshold: 0.5,
    model_path: "",
    llama_server_path: "",
    setup_completed: false,
  };
  let pendingFiles = [];
  let nextFileId = 0;
  let avatarState = "idle";
  let avatarReplyTimer = null;

  const AVATAR_STATES = [
    "idle",
    "typing",
    "thinking",
    "listening",
    "replying",
  ];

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
    llamaStatusText.textContent = online
      ? "llama-server online"
      : "llama-server offline";
  }

  function applyAssistantName(name) {
    const cleaned =
      typeof name === "string" && name.trim() ? name.trim() : "Jarvis";
    const initial = cleaned.charAt(0).toUpperCase();
    document.title = cleaned;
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
      assistant_name: data.assistant_name || base.assistant_name || "Jarvis",
      wake_word_model:
        data.wake_word_model || base.wake_word_model || "hey_jarvis",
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
    };
  }

  function populateSettingsForm(settings) {
    if (!settings) {
      return;
    }
    if (settingAssistantName) {
      settingAssistantName.value = settings.assistant_name || "Jarvis";
    }
    if (settingModelPath) {
      settingModelPath.value = settings.model_path || "";
    }
    if (settingLlamaServerPath) {
      settingLlamaServerPath.value = settings.llama_server_path || "";
    }
    if (settingWakeWordModel) {
      settingWakeWordModel.value = settings.wake_word_model || "hey_jarvis";
    }
    if (settingWakeWordThreshold) {
      const threshold = Number(settings.wake_word_threshold);
      settingWakeWordThreshold.value = Number.isFinite(threshold)
        ? String(threshold)
        : "0.5";
    }
  }

  function populateSetupForm(settings) {
    if (!settings) {
      return;
    }
    if (setupAssistantName) {
      setupAssistantName.value = settings.assistant_name || "Jarvis";
    }
    if (setupModelPath) {
      setupModelPath.value = settings.model_path || "";
    }
    if (setupLlamaServerPath) {
      setupLlamaServerPath.value = settings.llama_server_path || "";
    }
    if (setupWakeWordModel) {
      setupWakeWordModel.value = settings.wake_word_model || "hey_jarvis";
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
    const modelPath = (settingModelPath?.value || "").trim();
    const llamaServerPath = (settingLlamaServerPath?.value || "").trim();
    const wakeWordModel = (settingWakeWordModel?.value || "").trim();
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
    try {
      const response = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          assistant_name: assistantName,
          model_path: modelPath,
          llama_server_path: llamaServerPath,
          wake_word_model: wakeWordModel,
          wake_word_threshold: wakeWordThreshold,
        }),
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      currentSettings = settingsFromPayload(data, {
        ...currentSettings,
        assistant_name: assistantName,
        model_path: modelPath,
        llama_server_path: llamaServerPath,
        wake_word_model: wakeWordModel,
        wake_word_threshold: wakeWordThreshold,
      });
      applyAssistantName(currentSettings.assistant_name);
      populateSettingsForm(currentSettings);
      populateSetupForm(currentSettings);
      if (data.restart_required) {
        showSettingsNotice(
          "Settings saved. Restart Jarvis to apply the new model or llama-server path."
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
          assistant_name: assistantName || "Jarvis",
          model_path: modelPath,
          llama_server_path: llamaServerPath,
          wake_word_model: wakeWordModel || "hey_jarvis",
          setup_completed: true,
        }),
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const data = await response.json();
      currentSettings = settingsFromPayload(data, {
        ...currentSettings,
        assistant_name: assistantName || "Jarvis",
        model_path: modelPath,
        llama_server_path: llamaServerPath,
        wake_word_model: wakeWordModel || "hey_jarvis",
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
    if (options && options.toolLogs) {
      const logs = document.createElement("div");
      logs.className = "tool-logs";
      bubble.appendChild(logs);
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
    return { row, bubble, content, meta, thoughtBadge: null, metricsPill: null };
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
    if (!parts.length) {
      return;
    }
    if (!message.metricsPill) {
      const pill = document.createElement("span");
      pill.className = "message-metrics";
      message.meta.appendChild(pill);
      message.metricsPill = pill;
    }
    message.metricsPill.textContent = parts.join(" · ");
    updateMessageMetaVisibility(message);
  }

  function addToolLog(message, toolText) {
    if (!message || !message.bubble) {
      return;
    }
    let logs = message.bubble.querySelector(".tool-logs");
    if (!logs) {
      logs = document.createElement("div");
      logs.className = "tool-logs";
      message.bubble.appendChild(logs);
    }
    const chip = document.createElement("span");
    chip.className = "tool-chip";
    chip.textContent = toolText;
    logs.appendChild(chip);
    scrollToBottom();
  }

  async function fetchHealth() {
    try {
      const response = await fetch("/health", { cache: "no-store" });
      if (!response.ok) {
        throw new Error("health check failed");
      }
      const data = await response.json();
      const reachable = Boolean(
        data.llama_reachable ??
          (typeof data.llama_server === "boolean"
            ? data.llama_server
            : data.llama_server === "online")
      );
      setLlamaStatus(reachable);
      if (typeof data.voice_active === "boolean" && !voiceActive) {
        setVoiceStatus(data.voice_active, null);
      }
    } catch (_error) {
      setLlamaStatus(false);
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

  function renderReminders(reminders) {
    remindersList.innerHTML = "";
    remindersCount.textContent = String(reminders.length);
    if (!reminders.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "No pending reminders, sir.";
      remindersList.appendChild(empty);
      return;
    }
    for (const reminder of reminders) {
      const card = document.createElement("div");
      card.className = "reminder-card";
      const message = document.createElement("p");
      message.textContent = reminder.message || "";
      const time = document.createElement("time");
      time.textContent = reminder.due_at || "";
      card.appendChild(message);
      card.appendChild(time);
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

    try {
      if (files.length) {
        const form = new FormData();
        form.append("message", messageText);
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
            think: thinkEnabled ? true : null,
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
              addToolLog(assistant, event.tool);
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

  thinkToggle.addEventListener("click", () => {
    thinkEnabled = !thinkEnabled;
    thinkToggle.classList.toggle("active", thinkEnabled);
    thinkToggle.setAttribute("aria-pressed", String(thinkEnabled));
    thinkToggle.title = thinkEnabled
      ? "Thinking mode is ON for the next message"
      : "Force thinking mode for the next message";
  });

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

  fetchSettings();
  fetchHealth();
  fetchVoiceStatus();
  fetchReminders();
  setInterval(() => {
    fetchHealth();
    fetchVoiceStatus();
  }, 5000);
})();
