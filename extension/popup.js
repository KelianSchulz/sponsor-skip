function isGermanBrowserUi() {
  return (
    typeof navigator !== "undefined" &&
    typeof navigator.language === "string" &&
    navigator.language.toLowerCase().startsWith("de")
  );
}

function formatTime(totalSeconds) {
  const secs = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(secs / 3600);
  const minutes = Math.floor((secs % 3600) / 60);
  const rem = secs % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(rem).padStart(2, "0");
  if (hours > 0) {
    return hours + ":" + mm + ":" + ss;
  }
  return mm + ":" + ss;
}

function parseYouTubeUrl(urlString) {
  if (!urlString) {
    return { kind: "other", videoId: null };
  }
  try {
    const url = new URL(urlString);
    if (url.hostname !== "www.youtube.com" && url.hostname !== "youtube.com") {
      return { kind: "other", videoId: null };
    }
    if (url.pathname.startsWith("/shorts/")) {
      return { kind: "shorts", videoId: null };
    }
    if (url.pathname === "/watch") {
      const videoId = url.searchParams.get("v");
      if (videoId) {
        return { kind: "watch", videoId: videoId };
      }
    }
    return { kind: "youtube_other", videoId: null };
  } catch {
    return { kind: "other", videoId: null };
  }
}

function renderSegments(segments, method) {
  const statusBox = document.getElementById("status-box");
  const list = document.getElementById("segments-list");
  const badge = document.getElementById("method-badge");
  list.innerHTML = "";

  if (!segments || segments.length === 0) {
    statusBox.textContent = "No sponsor segments detected in this video.";
  } else {
    statusBox.textContent = "Detected sponsor segments (" + segments.length + "):";
    for (const seg of segments) {
      const li = document.createElement("li");
      li.className = "segment-item";

      const rangeSpan = document.createElement("span");
      rangeSpan.textContent = formatTime(seg.start) + " – " + formatTime(seg.end);

      const durSpan = document.createElement("span");
      durSpan.className = "segment-duration";
      durSpan.textContent = Math.max(1, Math.round(seg.end - seg.start)) + "s";

      li.appendChild(rangeSpan);
      li.appendChild(durSpan);
      list.appendChild(li);
    }
  }

  if (method) {
    badge.textContent = "Detector: " + method;
    badge.hidden = false;
  } else {
    badge.hidden = true;
  }
}

async function refreshPopup() {
  const toggle = document.getElementById("enabled-toggle");
  const statusBox = document.getElementById("status-box");
  const list = document.getElementById("segments-list");
  const badge = document.getElementById("method-badge");

  const stored = await chrome.storage.local.get({ enabled: true });
  const enabled = stored.enabled !== false;
  toggle.checked = enabled;

  if (!enabled) {
    statusBox.textContent = "Paused — toggle on to detect sponsor segments.";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const activeTab = tabs && tabs[0];
  const parsed = parseYouTubeUrl(activeTab && activeTab.url);

  if (parsed.kind === "shorts") {
    statusBox.textContent = "YouTube Shorts are not supported.";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  if (parsed.kind !== "watch") {
    statusBox.textContent = "Open a YouTube video to see detected sponsor segments.";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  const response = await chrome.runtime.sendMessage({
    type: "getPopupState",
    tabId: activeTab.id,
    videoId: parsed.videoId,
  });

  if (!response || !response.ok) {
    statusBox.textContent = "Analyzing transcript…";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  if (response.status === "livestream") {
    statusBox.textContent = "Livestreams are skipped (no static transcript).";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  if (response.status === "no_captions") {
    statusBox.textContent = isGermanBrowserUi()
      ? "Keine Untertitel – keine Erkennung möglich"
      : "No captions — detection not possible.";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  if (response.status === "de_unsupported") {
    statusBox.textContent = "Deutsch: noch nicht unterstützt";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  if (response.status === "loading") {
    statusBox.textContent = "Analyzing transcript…";
    list.innerHTML = "";
    badge.hidden = true;
    return;
  }

  if (response.status === "ready") {
    renderSegments(response.segments, response.method);
    return;
  }

  statusBox.textContent = "Open a YouTube video to see detected sponsor segments.";
}

document.addEventListener("DOMContentLoaded", function () {
  const toggle = document.getElementById("enabled-toggle");
  toggle.addEventListener("change", async function () {
    await chrome.storage.local.set({ enabled: toggle.checked });
    await refreshPopup();
  });
  refreshPopup();
});
