const chatContainer = document.getElementById("chat-container");
const emptyState = document.getElementById("empty-state");
const promptInput = document.getElementById("prompt-input");
const pasteBtn = document.getElementById("paste-btn");
const playBtn = document.getElementById("play-btn");
const resetBtn = document.getElementById("reset-btn");

// Client-side conversation history
let history = [];
let isGenerating = false;

pasteBtn.addEventListener("click", async () => {
    try {
    const text = await navigator.clipboard.readText();
    promptInput.value = text;
    promptInput.focus();
    } catch (err) {
    alert("Clipboard permission denied. Use Ctrl+V / Cmd+V directly.");
    }
});

resetBtn.addEventListener("click", () => {
    history = [];
    chatContainer.innerHTML = "";
    chatContainer.appendChild(emptyState);
    promptInput.placeholder = "Paste the complaint here...";
    promptInput.value = "";
});

promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitPrompt();
    }
});

playBtn.addEventListener("click", submitPrompt);

function appendMessage(role, text) {
    if (emptyState.parentNode) emptyState.remove();

    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.textContent = text;

    if (role === "assistant") {
    const copyBtn = document.createElement("button");
    copyBtn.className = "copy-btn";
    copyBtn.innerHTML = '<span class="material-symbols-outlined">content_copy</span> Copy Excuse';
    copyBtn.onclick = () => {
        navigator.clipboard.writeText(text);
        copyBtn.innerHTML = '<span class="material-symbols-outlined">check</span> Copied!';
        setTimeout(() => (copyBtn.innerHTML = '<span class="material-symbols-outlined">content_copy</span> Copy Excuse'), 1500);
    };
    div.appendChild(document.createElement("br"));
    div.appendChild(copyBtn);
    }

    chatContainer.appendChild(div);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return div;
}

async function submitPrompt() {
    const text = promptInput.value.trim();
    if (!text || isGenerating) return;

    isGenerating = true;
    playBtn.disabled = true;
    promptInput.value = "";
    promptInput.placeholder = "Fine-tune the excuse (e.g. 'Make it more formal' or 'Blame DNS')...";

    // 1. Render user prompt and save to history
    appendMessage("user", text);
    history.push({ role: "user", content: text });

    // 2. Create ephemeral intermediate box
    const thinkingBox = document.createElement("div");
    thinkingBox.className = "thinking-box";
    thinkingBox.innerHTML = `<div class="thinking-step">Starting LangGraph pipeline...</div>`;
    chatContainer.appendChild(thinkingBox);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    try {
    const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history })
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop();

        for (const frame of frames) {
        if (!frame.startsWith("data: ")) continue;
        const data = JSON.parse(frame.slice(6));

        if (data.event === "final_result") {
            // 3. Delete intermediate box and render final excuse
            thinkingBox.remove();
            appendMessage("assistant", data.excuse);
            history.push({ role: "assistant", content: data.excuse });
        } else if (data.event === "error") {
            thinkingBox.remove();
            appendMessage("assistant", `Error: ${data.detail}`);
        } else {
            // Append intermediate node/tool status
            const step = document.createElement("div");
            step.className = "thinking-step";
            step.innerHTML = `<span class="material-symbols-outlined" style="font-size:14px">bolt</span> ${data.message || JSON.stringify(data)}`;
            thinkingBox.appendChild(step);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
        }
    }
    } catch (err) {
    thinkingBox.remove();
    appendMessage("assistant", `Connection error: ${err.message}`);
    } finally {
    isGenerating = false;
    playBtn.disabled = false;
    promptInput.focus();
    }
}

const modal = document.getElementById("app-modal");
const modalTitle = document.getElementById("modal-title");
const modalBody = document.getElementById("modal-body");

document.getElementById("modal-close").onclick = () => modal.close();
// Close when clicking outside the modal box
modal.addEventListener("click", (e) => {
  if (e.target === modal) modal.close();
});

function openModal(title, htmlContent) {
  modalTitle.textContent = title;
  modalBody.innerHTML = htmlContent;
  modal.showModal();
}

// 1. MORALE ENDPOINT (POST /api/morale)
async function loadMorale() {
  openModal("☕ Morale Boost", `<p>Generating corporate survival story...</p>`);
  try {
    const res = await fetch("/api/morale", { method: "POST" });
    const data = await res.json();
    const words = (data.words || []).map(w => `<b>${w}</b>`).join(", ");
    modalBody.innerHTML = `
      ${words ? `<div style="font-size:0.8rem;color:var(--muted)">Seed words: ${words}</div>` : ""}
      <p style="font-size:1rem;">${data.story || data.message || JSON.stringify(data)}</p>
      <button id="reroll-morale" class="btn" style="background:var(--accent);color:white;align-self:flex-start;">
        <span class="material-icons" style="font-size:16px">refresh</span> Another One
      </button>
    `;
    document.getElementById("reroll-morale").onclick = loadMorale;
  } catch (err) {
    modalBody.innerHTML = `<p>Failed to boost morale: ${err.message}</p>`;
  }
}
document.getElementById("morale-btn").onclick = loadMorale;

/**
// 2. STATS ENDPOINT (GET /api/stats)
document.getElementById("stats-btn").onclick = async () => {
  openModal("📊 System Stats & Metrics", `<p>Loading metrics...</p>`);
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    modalBody.innerHTML = `<pre class="modal-pre">${JSON.stringify(data, null, 2)}</pre>`;
  } catch (err) {
    modalBody.innerHTML = `<p>Error loading stats: ${err.message}</p>`;
  }
};
 */

// 3. HEALTH ENDPOINT (GET /api/health)
document.getElementById("health-btn").onclick = async () => {
  openModal("🩺 System Health", `<p>Checking dependencies...</p>`);
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const badgeColor = res.ok ? "#22c55e" : "#ef4444";
    modalBody.innerHTML = `
      <div>Status: <strong style="color:${badgeColor}">${(data.status || res.status).toString().toUpperCase()}</strong></div>
      <pre class="modal-pre">${JSON.stringify(data, null, 2)}</pre>
    `;
  } catch (err) {
    modalBody.innerHTML = `<p>Health check unreachable: ${err.message}</p>`;
  }
};

// 4. CONFIG ENDPOINT (GET & PATCH /api/config)
document.getElementById("config-btn").onclick = async () => {
  openModal("⚙️ Runtime Configuration", `<p>Fetching current config...</p>`);
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();

    modalBody.innerHTML = `
      <form id="config-form" style="display:flex;flex-direction:column;gap:0.85rem;">
        <div class="form-group">
          <label>LLM Provider / Source</label>
          <input name="llm_provider" value="${cfg.llm_provider ?? ""}" placeholder="e.g. openai, ollama, anthropic" />
        </div>
        <div class="form-group">
          <label>Model Name</label>
          <input name="model_name" value="${cfg.model_name ?? ""}" placeholder="e.g. gpt-4o-mini, llama3" />
        </div>
        <div class="form-group">
          <label>Temperature</label>
          <input name="temperature" type="number" step="0.1" min="0" max="2" value="${cfg.temperature ?? 0.7}" />
        </div>
        <button type="submit" class="btn" style="background:var(--accent);color:white;align-self:flex-start;">
          Save Settings
        </button>
        <div id="config-status" style="font-size:0.82rem;color:#22c55e;"></div>
      </form>
    `;

    document.getElementById("config-form").onsubmit = async (e) => {
      e.preventDefault();
      const formData = new FormData(e.target);
      const payload = {
        llm_provider: formData.get("llm_provider"),
        model_name: formData.get("model_name"),
        temperature: parseFloat(formData.get("temperature"))
      };

      const saveRes = await fetch("/api/config", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const statusEl = document.getElementById("config-status");
      if (saveRes.ok) {
        statusEl.style.color = "#22c55e";
        statusEl.textContent = "✓ Settings updated live.";
      } else {
        statusEl.style.color = "#ef4444";
        statusEl.textContent = `✗ Failed (${saveRes.status})`;
      }
    };
  } catch (err) {
    modalBody.innerHTML = `<p>Error loading config: ${err.message}</p>`;
  }
};
