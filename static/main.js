/**
 * BullShip frontend client aligned with the FastAPI backend schemas.
 *
 * Mounted at "/" by app/bull_ship/app.py; all API routes live under "/api".
 *
 * @typedef {"online" | "dummy" | "local_qwen" | "local_smol"} ModelProvider
 * @typedef {"local_qwen" | "local_smol"} DownloadableModel
 * @typedef {{ messages: string[] }} GenerateRequest
 * @typedef {{ model: ModelProvider }} SetModelRequest
 * @typedef {{ model: DownloadableModel }} DownloadModelRequest
 * @typedef {{ results: string | null, error: string | null }} SetupResponse
 * @typedef {{ timestamp: string, states: Record<string, unknown> }} StatusResponse
 * @typedef {{ story: string, words: string[] }} StoryResponse
 * @typedef {{ status: "up" | "down", detail: string | null }} ComponentStatus
 * @typedef {{ status: "healthy" | "unhealthy", timestamp: string, checks: Record<string, ComponentStatus> }} HealthResponse
 */

const API_BASE = "/api";
/** @type {readonly ModelProvider[]} */
const ALL_PROVIDERS = ["online", "dummy", "local_qwen", "local_smol"];
/** @type {readonly { key: DownloadableModel, label: string }[]} */
const LOCAL_MODELS = [
    { key: "local_smol", label: "local_smol (~386 MB)" },
    { key: "local_qwen", label: "local_qwen (~1120 MB)" },
];

const chatContainer = document.getElementById("chat-container");
const emptyState = document.getElementById("empty-state");
const promptInput = document.getElementById("prompt-input");
const pasteBtn = document.getElementById("paste-btn");
const playBtn = document.getElementById("play-btn");
const resetBtn = document.getElementById("reset-btn");

const modal = document.getElementById("app-modal");
const modalTitle = document.getElementById("modal-title");
const modalBody = document.getElementById("modal-body");

/** @type {string[]} Matches GenerateRequest.messages: list[str] */
let history = [];
let isGenerating = false;

/**
 * Escape HTML special characters before inserting untrusted strings.
 * @param {unknown} value
 * @returns {string}
 */
function escapeHtml(value) {
    return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

/**
 * Extract a human-readable error message from a FastAPI response body.
 * @param {Response} response
 * @returns {Promise<string>}
 */
async function readHttpError(response) {
    try {
        const body = await response.json();
        if (typeof body?.detail === "string") return body.detail;
        if (Array.isArray(body?.detail)) {
            return body.detail
                .map((item) => item?.msg || JSON.stringify(item))
                .join("; ");
        }
        if (typeof body?.error === "string") return body.error;
    } catch {
        // Ignore JSON parse errors and fall back to HTTP status text
    }
    return `HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}`;
}

/**
 * Parse a single SSE frame ("data: ...") into a string or JSON object.
 * Handles both plain-text chunks and JSON-serialized progress dicts.
 * @param {string} rawFrame
 * @returns {{ kind: "string", text: string } | { kind: "json", value: unknown } | null}
 */
function parseSseFrame(rawFrame) {
    const dataLines = rawFrame
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""));

    if (dataLines.length === 0) return null;
    const rawData = dataLines.join("\n").trim();
    if (!rawData) return null;

    if (rawData.startsWith("{") || rawData.startsWith("[")) {
        try {
            return { kind: "json", value: JSON.parse(rawData) };
        } catch {
            // Fall through and treat malformed JSON as plain text
        }
    }
    return { kind: "string", text: rawData };
}

/**
 * Append a progress line inside the thinking box safely.
 * @param {HTMLElement} thinkingBox
 * @param {string} text
 * @param {string} [icon]
 */
function appendThinkingStep(thinkingBox, text, icon = "bolt") {
    const step = document.createElement("div");
    step.className = "thinking-step";
    const iconEl = document.createElement("span");
    iconEl.className = "material-symbols-outlined";
    iconEl.style.fontSize = "14px";
    iconEl.textContent = icon;
    step.appendChild(iconEl);
    step.appendChild(document.createTextNode(` ${text}`));
    thinkingBox.appendChild(step);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

/**
 * Render a user or assistant message bubble in the chat container.
 * @param {"user" | "assistant"} role
 * @param {string} text
 * @returns {HTMLDivElement}
 */
function appendMessage(role, text) {
    if (emptyState.parentNode) emptyState.remove();

    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.textContent = text;

    if (role === "assistant") {
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-btn";
        copyBtn.innerHTML = '<span class="material-symbols-outlined">content_copy</span> Copy Excuse';
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(text);
                copyBtn.innerHTML = '<span class="material-symbols-outlined">check</span> Copied!';
                setTimeout(() => {
                    copyBtn.innerHTML = '<span class="material-symbols-outlined">content_copy</span> Copy Excuse';
                }, 1500);
            } catch {
                copyBtn.textContent = "Copy failed";
            }
        };
        div.appendChild(document.createElement("br"));
        div.appendChild(copyBtn);
    }

    chatContainer.appendChild(div);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return div;
}

pasteBtn.addEventListener("click", async () => {
    try {
        const text = await navigator.clipboard.readText();
        promptInput.value = text;
        promptInput.focus();
    } catch {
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

/**
 * Send GenerateRequest ({ messages: string[] }) to POST /api/generate and consume
 * the text/event-stream response via fetch() + ReadableStream (never EventSource).
 */
async function submitPrompt() {
    const text = promptInput.value.trim();
    if (!text || isGenerating) return;

    isGenerating = true;
    playBtn.disabled = true;
    promptInput.value = "";
    promptInput.placeholder = "Fine-tune the excuse (e.g. 'Make it more formal' or 'Blame DNS')...";

    appendMessage("user", text);
    history.push(text);

    const thinkingBox = document.createElement("div");
    thinkingBox.className = "thinking-box";
    appendThinkingStep(thinkingBox, "Starting LangGraph pipeline...", "progress_activity");
    chatContainer.appendChild(thinkingBox);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    let receivedFinalResult = false;
    let receivedError = false;
    let receivedEventCount = 0;
    let lastChunkText = "";

    try {
        /** @type {GenerateRequest} */
        const payload = { messages: [...history] };
        const response = await fetch(`${API_BASE}/generate`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            body: JSON.stringify(payload),
        });

        if (!response.ok) {
            const errMsg = await readHttpError(response);
            throw new Error(errMsg);
        }
        if (!response.body) {
            throw new Error("Streaming response body is empty.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        const handleFrame = (rawFrame) => {
            const parsed = parseSseFrame(rawFrame);
            if (!parsed) return;
            receivedEventCount += 1;

            if (parsed.kind === "string") {
                lastChunkText = parsed.text;
                appendThinkingStep(thinkingBox, parsed.text);
                return;
            }

            const data = /** @type {Record<string, unknown>} */ (parsed.value);
            if (data && typeof data === "object" && !Array.isArray(data)) {
                if (data.event === "final_result" && typeof data.excuse === "string") {
                    receivedFinalResult = true;
                    thinkingBox.remove();
                    appendMessage("assistant", data.excuse);
                    history.push(data.excuse);
                    return;
                }
                if (data.event === "error" || (typeof data.error === "string" && data.error)) {
                    receivedError = true;
                    thinkingBox.classList.add("error");
                    const detail = String(data.detail || data.error || "Unknown streaming error.");
                    appendThinkingStep(thinkingBox, `Error: ${detail}`, "error");
                    appendMessage("assistant", `Error: ${detail}`);
                    return;
                }
                const stepPrefix = typeof data.step === "string" ? `[${data.step}] ` : "";
                const messageText =
                    typeof data.message === "string"
                        ? data.message
                        : typeof data.detail === "string"
                            ? data.detail
                            : JSON.stringify(data);
                lastChunkText = `${stepPrefix}${messageText}`;
                appendThinkingStep(thinkingBox, lastChunkText);
                return;
            }

            const fallbackText = JSON.stringify(data);
            lastChunkText = fallbackText;
            appendThinkingStep(thinkingBox, fallbackText);
        };

        while (true) {
            const { done, value } = await reader.read();
            if (done) {
                buffer += decoder.decode();
                break;
            }
            buffer += decoder.decode(value, { stream: true });
            const normalized = buffer.replace(/\r\n/g, "\n");
            const frames = normalized.split("\n\n");
            buffer = frames.pop() ?? "";
            for (const frame of frames) {
                handleFrame(frame);
            }
        }

        // Flush any trailing SSE frame without a terminating blank line
        if (buffer.trim()) {
            handleFrame(buffer.replace(/\r\n/g, "\n"));
        }

        if (!receivedFinalResult && !receivedError) {
            thinkingBox.classList.add("done");
            if (receivedEventCount === 0) {
                appendThinkingStep(thinkingBox, "Stream completed with no events.", "info");
            } else {
                appendThinkingStep(
                    thinkingBox,
                    "Stream completed (backend emitted progress events only; no final_result event received).",
                    "check_circle",
                );
            }
        }
    } catch (err) {
        // Roll back the failed user message only if no assistant reply was stored
        thinkingBox.classList.add("error");
        const message = err instanceof Error ? err.message : String(err);
        appendThinkingStep(thinkingBox, `Stream failed: ${message}`, "error");
        appendMessage("assistant", `Connection error: ${message}`);
    } finally {
        isGenerating = false;
        playBtn.disabled = false;
        promptInput.focus();
    }
}

document.getElementById("modal-close").onclick = () => modal.close();
modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.close();
});

function openModal(title, htmlContent) {
    modalTitle.textContent = title;
    modalBody.innerHTML = htmlContent;
    if (!modal.open) modal.showModal();
}

/**
 * Fetch GET /api/setup/status and validate shape against StatusResponse.
 * @returns {Promise<StatusResponse>}
 */
async function fetchSetupStatus() {
    const res = await fetch(`${API_BASE}/setup/status`);
    if (!res.ok) {
        throw new Error(await readHttpError(res));
    }
    return /** @type {StatusResponse} */ (await res.json());
}

/**
 * Call POST /api/setup/set_model and return SetupResponse.
 * @param {ModelProvider} model
 * @returns {Promise<SetupResponse>}
 */
async function postSetModel(model) {
    /** @type {SetModelRequest} */
    const body = { model };
    const res = await fetch(`${API_BASE}/setup/set_model`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        throw new Error(await readHttpError(res));
    }
    return /** @type {SetupResponse} */ (await res.json());
}

/**
 * Call POST /api/setup/download_model and return SetupResponse.
 * @param {DownloadableModel} model
 * @returns {Promise<SetupResponse>}
 */
async function postDownloadModel(model) {
    /** @type {DownloadModelRequest} */
    const body = { model };
    const res = await fetch(`${API_BASE}/setup/download_model`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        throw new Error(await readHttpError(res));
    }
    return /** @type {SetupResponse} */ (await res.json());
}

// 1. STORY / MORALE ENDPOINT (GET /api/story -> StoryResponse)
async function loadMorale() {
    openModal("☕ Morale Boost", `<p class="status-feedback info">Generating corporate survival story...</p>`);
    try {
        const res = await fetch(`${API_BASE}/story`);
        if (!res.ok) {
            throw new Error(await readHttpError(res));
        }
        /** @type {StoryResponse} */
        const data = await res.json();
        const wordsHtml = Array.isArray(data.words) && data.words.length > 0
            ? `<div class="modal-meta">Seed words: ${data.words.map((w) => `<b>${escapeHtml(w)}</b>`).join(", ")}</div>`
            : "";
        modalBody.innerHTML = `
            ${wordsHtml}
            <p style="font-size:1rem;white-space:pre-wrap;">${escapeHtml(data.story || "No story returned.")}</p>
            <button id="reroll-morale" type="button" class="btn btn-primary" style="align-self:flex-start;">
                <span class="material-symbols-outlined">refresh</span> Another One
            </button>
        `;
        document.getElementById("reroll-morale").onclick = loadMorale;
    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        modalBody.innerHTML = `<p class="status-feedback err">Failed to generate story: ${escapeHtml(message)}</p>`;
    }
}
document.getElementById("morale-btn").onclick = loadMorale;

// 2. STATS / SETUP STATUS ENDPOINT (GET /api/setup/status -> StatusResponse)
document.getElementById("stats-btn").onclick = async () => {
    openModal("📊 System Status & Metrics", `<p class="status-feedback info">Loading status...</p>`);
    try {
        const data = await fetchSetupStatus();
        const entries = Object.entries(data.states || {});
        const rowsHtml = entries
            .map(([key, value]) => {
                let badgeHtml = `<span>${escapeHtml(value)}</span>`;
                if (typeof value === "boolean") {
                    badgeHtml = value
                        ? `<span class="badge up">READY</span>`
                        : `<span class="badge down">MISSING</span>`;
                } else if (key === "Active LLM model") {
                    badgeHtml = `<span class="badge active">${escapeHtml(value)}</span>`;
                }
                return `<div class="kv-row"><span>${escapeHtml(key)}</span>${badgeHtml}</div>`;
            })
            .join("");
        const timestamp = data.timestamp ? new Date(data.timestamp).toLocaleString() : "unknown";
        modalBody.innerHTML = `
            <div class="modal-meta">Recorded at: ${escapeHtml(timestamp)}</div>
            <div class="kv-list">${rowsHtml}</div>
        `;
    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        modalBody.innerHTML = `<p class="status-feedback err">Error loading status: ${escapeHtml(message)}</p>`;
    }
};

// 3. HEALTH ENDPOINT (GET /api/health -> HealthResponse)
document.getElementById("health-btn").onclick = async () => {
    openModal("🩺 System Health", `<p class="status-feedback info">Checking dependencies...</p>`);
    try {
        const res = await fetch(`${API_BASE}/health`);
        /** @type {HealthResponse} */
        const data = await res.json();
        const isHealthy = data.status === "healthy" && res.ok;
        const badgeClass = isHealthy ? "up" : "down";
        const checksHtml = Object.entries(data.checks || {})
            .map(([name, info]) => {
                const ok = info?.status === "up";
                const detail = info?.detail ? ` — ${escapeHtml(info.detail)}` : "";
                return `<div class="kv-row"><span>${escapeHtml(name)}${detail}</span><span class="badge ${ok ? "up" : "down"}">${escapeHtml((info?.status || "unknown").toUpperCase())}</span></div>`;
            })
            .join("");
        const timestamp = data.timestamp ? new Date(data.timestamp).toLocaleString() : "unknown";
        modalBody.innerHTML = `
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span>Overall: <span class="badge ${badgeClass}">${escapeHtml((data.status || String(res.status)).toUpperCase())}</span></span>
                <span class="modal-meta">${escapeHtml(timestamp)}</span>
            </div>
            <div class="kv-list">${checksHtml}</div>
        `;
    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        modalBody.innerHTML = `<p class="status-feedback err">Health check unreachable: ${escapeHtml(message)}</p>`;
    }
};

// 4. CONFIG / MODEL SETUP (GET /api/setup/status, POST /api/setup/set_model, POST /api/setup/download_model)
async function renderConfigModal(feedback = null) {
    try {
        const statusData = await fetchSetupStatus();
        const states = statusData.states || {};
        const activeModel = String(states["Active LLM model"] ?? "online");

        const optionsHtml = ALL_PROVIDERS
            .map((provider) => {
                const ready = states[`LLM ${provider} availability`];
                const type = states[`LLM ${provider} type`] || "";
                const suffix = ready === false ? " (not downloaded)" : type ? ` (${type})` : "";
                const selected = provider === activeModel ? "selected" : "";
                return `<option value="${escapeHtml(provider)}" ${selected}>${escapeHtml(provider + suffix)}</option>`;
            })
            .join("");

        const downloadsHtml = LOCAL_MODELS
            .map(({ key, label }) => {
                const ready = Boolean(states[`LLM ${key} availability`]);
                return `
                    <div class="download-row">
                        <div class="download-info">
                            <strong>${escapeHtml(label)}</strong>
                            <span class="badge ${ready ? "up" : "down"}">${ready ? "CACHED" : "MISSING"}</span>
                        </div>
                        <button
                            type="button"
                            class="btn btn-secondary download-model-btn"
                            data-model="${escapeHtml(key)}"
                        >
                            <span class="material-symbols-outlined">download</span>
                            ${ready ? "Verify" : "Download"}
                        </button>
                    </div>
                `;
            })
            .join("");

        modalBody.innerHTML = `
            <form id="config-form" style="display:flex;flex-direction:column;gap:0.75rem;">
                <div class="form-group">
                    <label for="active-model-select">Active LLM Provider</label>
                    <select id="active-model-select" name="model">${optionsHtml}</select>
                </div>
                <button id="save-model-btn" type="submit" class="btn btn-primary" style="align-self:flex-start;">
                    Switch Active Model
                </button>
            </form>
            <div style="border-top:1px solid var(--border);padding-top:0.85rem;display:flex;flex-direction:column;gap:0.5rem;">
                <div class="modal-meta">Local GGUF Model Cache</div>
                <div class="download-grid">${downloadsHtml}</div>
            </div>
            <div id="config-status" class="status-feedback ${feedback ? escapeHtml(feedback.kind) : "info"}">${feedback ? escapeHtml(feedback.text) : ""}</div>
        `;

        const form = document.getElementById("config-form");
        const selectEl = document.getElementById("active-model-select");
        const saveBtn = document.getElementById("save-model-btn");
        const statusEl = document.getElementById("config-status");
        const downloadBtns = Array.from(modalBody.querySelectorAll(".download-model-btn"));

        const setControlsBusy = (busy) => {
            selectEl.disabled = busy;
            saveBtn.disabled = busy;
            downloadBtns.forEach((btn) => {
                btn.disabled = busy;
            });
        };

        form.onsubmit = async (e) => {
            e.preventDefault();
            const chosenModel = /** @type {ModelProvider} */ (selectEl.value);
            setControlsBusy(true);
            statusEl.className = "status-feedback info";
            statusEl.textContent = `Switching active model to "${chosenModel}"...`;
            try {
                const resp = await postSetModel(chosenModel);
                if (resp.error) {
                    statusEl.className = "status-feedback err";
                    statusEl.textContent = resp.error;
                    setControlsBusy(false);
                    return;
                }
                await renderConfigModal({
                    kind: "ok",
                    text: resp.results || `Model set to ${chosenModel} successfully.`,
                });
            } catch (err) {
                const message = err instanceof Error ? err.message : String(err);
                statusEl.className = "status-feedback err";
                statusEl.textContent = `Failed to switch model: ${message}`;
                setControlsBusy(false);
            }
        };

        downloadBtns.forEach((btn) => {
            btn.onclick = async () => {
                const modelKey = /** @type {DownloadableModel} */ (btn.dataset.model);
                const originalHtml = btn.innerHTML;
                setControlsBusy(true);
                btn.textContent = "Downloading...";
                statusEl.className = "status-feedback info";
                statusEl.textContent = `Downloading "${modelKey}" into local cache... this may take a few minutes.`;
                try {
                    const resp = await postDownloadModel(modelKey);
                    if (resp.error) {
                        statusEl.className = "status-feedback err";
                        statusEl.textContent = resp.error;
                        btn.innerHTML = originalHtml;
                        setControlsBusy(false);
                        return;
                    }
                    await renderConfigModal({
                        kind: "ok",
                        text: resp.results || `Model "${modelKey}" is ready.`,
                    });
                } catch (err) {
                    const message = err instanceof Error ? err.message : String(err);
                    statusEl.className = "status-feedback err";
                    statusEl.textContent = `Download failed: ${message}`;
                    btn.innerHTML = originalHtml;
                    setControlsBusy(false);
                }
            };
        });
    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        modalBody.innerHTML = `<p class="status-feedback err">Error loading model setup: ${escapeHtml(message)}</p>`;
    }
}

document.getElementById("config-btn").onclick = async () => {
    openModal("⚙️ LLM Setup & Model Config", `<p class="status-feedback info">Fetching current setup status...</p>`);
    await renderConfigModal();
};
