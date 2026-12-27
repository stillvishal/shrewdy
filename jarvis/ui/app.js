(function () {
  "use strict";

  const chatEl = document.getElementById("chat");
  const emptyState = document.getElementById("empty-state");
  const composer = document.getElementById("composer");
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

  let thinkEnabled = false;
  let streaming = false;
  let voiceActive = false;
  let remindersOpen = false;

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
    if (options && options.toolLogs) {
      const logs = document.createElement("div");
      logs.className = "tool-logs";
      bubble.appendChild(logs);
    }
    row.appendChild(bubble);
    chatEl.appendChild(row);
    scrollToBottom();
    return { row, bubble, content };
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

  async function sendMessage() {
    const messageText = input.value.trim();
    if (!messageText || streaming) {
      return;
    }
    streaming = true;
    sendButton.disabled = true;
    input.value = "";
    resizeInput();

    addMessage("user", messageText);
    const assistant = addMessage("assistant", "", { toolLogs: true });
    assistant.bubble.classList.add("streaming");
    let completed = false;
    let receivedText = false;

    try {
      const response = await fetch("/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: messageText,
          think: thinkEnabled ? true : null,
        }),
      });

      if (!response.ok || !response.body) {
        let detail = `Request failed (${response.status})`;
        try {
          const body = await response.json();
          if (body && body.detail) {
            detail = String(body.detail);
          }
        } catch (_error) {
          // Keep the HTTP status message.
        }
        throw new Error(detail);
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
          if (typeof event.token === "string" && event.token) {
            receivedText = true;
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
    } catch (error) {
      assistant.bubble.classList.add("error");
      assistant.bubble.classList.remove("streaming");
      assistant.content.textContent = `Error: ${error.message || error}`;
      scrollToBottom();
    } finally {
      assistant.bubble.classList.remove("streaming");
      streaming = false;
      sendButton.disabled = false;
      input.focus();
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

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });

  input.addEventListener("input", resizeInput);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  fetchHealth();
  fetchVoiceStatus();
  fetchReminders();
  setInterval(() => {
    fetchHealth();
    fetchVoiceStatus();
  }, 5000);
})();
