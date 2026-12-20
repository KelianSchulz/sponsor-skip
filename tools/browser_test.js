#!/usr/bin/env node
/**
 * Live browser test for the Sponsor Skip Chrome extension.
 *
 * Launches a visible (headed) Chromium with the unpacked extension loaded,
 * visits up to 5 YouTube videos, and checks per video:
 *   1. Captions intercepted (timedtext or get_transcript, aborts on 429 / Captcha)
 *   2. Backend request (POST /segments vs GET /segments) or local detection
 *   3. Skip button appears during a sponsor segment
 *   4. Clicking the button jumps forward to the segment end
 *
 * Usage:
 *   node tools/browser_test.js [--extension extension] [--no-backend] [--videos id1[:seek],id2[:seek]]
 */

const fs = require("fs");
const os = require("os");
const path = require("path");
const { chromium } = require("playwright");

const DEFAULT_VIDEOS = [
  { id: "ou2hxM9-zIE", seek: 90 },
  { id: "OouRau_BQGo", seek: 65 },
];
const MAX_VIDEOS = 5;

function parseArgs(argv) {
  const options = {
    extensionDir: path.resolve(__dirname, "..", "extension"),
    noBackend: false,
    videos: DEFAULT_VIDEOS,
    timeoutMs: 25000,
  };

  for (let i = 2; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--extension" && i + 1 < argv.length) {
      options.extensionDir = path.resolve(argv[++i]);
    } else if (arg === "--no-backend") {
      options.noBackend = true;
    } else if (arg === "--timeout" && i + 1 < argv.length) {
      options.timeoutMs = Number(argv[++i]) * 1000;
    } else if (arg === "--videos" && i + 1 < argv.length) {
      options.videos = argv[++i]
        .split(",")
        .filter(Boolean)
        .map((entry) => {
          const [id, seekStr] = entry.split(":");
          return { id: id.trim(), seek: seekStr ? Number(seekStr) : null };
        });
    } else if (arg === "--help" || arg === "-h") {
      console.log(
        "Usage: node tools/browser_test.js [--extension dir] [--no-backend] [--timeout sec] [--videos id1[:seek],...]"
      );
      process.exit(0);
    }
  }

  if (options.videos.length > MAX_VIDEOS) {
    throw new Error(`At most ${MAX_VIDEOS} videos per run are allowed (got ${options.videos.length}).`);
  }
  return options;
}

async function dismissConsentIfPresent(page) {
  const selectors = [
    'button[aria-label*="Accept all" i]',
    'button[aria-label*="Alle akzeptieren" i]',
    'button:has-text("Accept all")',
    'button:has-text("Alle akzeptieren")',
    'button:has-text("Reject all")',
    'button:has-text("Alle ablehnen")',
  ];
  for (const selector of selectors) {
    const btn = page.locator(selector).first();
    if (await btn.isVisible({ timeout: 1000 }).catch(() => false)) {
      await btn.click().catch(() => {});
      await page.waitForTimeout(500);
      return true;
    }
  }
  return false;
}

async function checkForCaptchaOrBlock(page) {
  const url = page.url();
  if (url.includes("/sorry/") || url.includes("consent.youtube.com/m?continue=")) {
    return `Redirected to ${url}`;
  }
  const bodyText = await page.evaluate(() => document.body?.innerText?.slice(0, 1000) || "").catch(() => "");
  if (/unusual traffic|verify you are human|captcha|confirm you.?re not a bot/i.test(bodyText)) {
    return "Detected anti-bot / Captcha prompt on page";
  }
  return null;
}

async function testVideo(context, page, video, options) {
  const state = {
    videoId: video.id,
    captionsIntercepted: false,
    captionSource: null,
    captionStatus: null,
    backendMethod: options.noBackend ? "none (local)" : "none",
    buttonAppeared: false,
    clickJumped: false,
    jumpFrom: null,
    jumpTo: null,
    blocked: null,
    logs: [],
  };

  const onConsole = (msg) => {
    const text = msg.text();
    if (text.includes("[Sponsor Skip]")) {
      state.logs.push(text);
    }
  };

  const onResponse = (response) => {
    const url = response.url();
    const status = response.status();
    if (url.includes("/api/timedtext")) {
      state.captionStatus = status;
      if (status === 429) {
        state.blocked = `HTTP 429 on timedtext`;
      } else if (status === 200) {
        state.captionsIntercepted = true;
        state.captionSource = "timedtext";
      }
    } else if (url.includes("/youtubei/v1/get_transcript")) {
      state.captionStatus = status;
      if (status === 429) {
        state.blocked = `HTTP 429 on get_transcript`;
      } else if (status === 200) {
        state.captionsIntercepted = true;
        state.captionSource = "get_transcript";
      }
    } else if (url.includes("localhost:8000/segments") || url.includes("127.0.0.1:8000/segments")) {
      state.backendMethod = `${response.request().method()} (${status})`;
    }
  };

  page.on("console", onConsole);
  page.on("response", onResponse);

  try {
    await page.goto(`https://www.youtube.com/watch?v=${video.id}`, { waitUntil: "domcontentloaded", timeout: 30000 });
    await dismissConsentIfPresent(page);

    const blockReason = await checkForCaptchaOrBlock(page);
    if (blockReason) {
      state.blocked = blockReason;
      return state;
    }

    await page.waitForSelector("video.html5-main-video", { timeout: 15000 });

    // Wait for captions interception or button segments attribute or timeout.
    const deadline = Date.now() + options.timeoutMs;
    let detectedSegments = null;
    while (Date.now() < deadline) {
      if (state.blocked) {
        return state;
      }
      const btnData = await page
        .evaluate(() => {
          const btn = document.querySelector(".sponsor-skip-button");
          if (!btn) return null;
          return {
            segments: btn.dataset.segments ? JSON.parse(btn.dataset.segments) : null,
            source: btn.dataset.transcriptSource || null,
          };
        })
        .catch(() => null);
      if (btnData && btnData.source) {
        state.captionsIntercepted = true;
        state.captionSource = state.captionSource || btnData.source;
      }
      if (btnData && Array.isArray(btnData.segments) && btnData.segments.length > 0) {
        detectedSegments = btnData.segments;
        break;
      }
      if (state.captionsIntercepted && !options.noBackend && state.backendMethod !== "none") {
        // Give content.js a moment to process the response.
        await page.waitForTimeout(1000);
        break;
      }
      await page.waitForTimeout(500);
    }

    const blockAfterWait = await checkForCaptchaOrBlock(page);
    if (blockAfterWait) {
      state.blocked = blockAfterWait;
      return state;
    }

    const seekTarget =
      detectedSegments && detectedSegments.length > 0
        ? detectedSegments[0].start + Math.min(2, (detectedSegments[0].end - detectedSegments[0].start) / 2)
        : video.seek;

    if (seekTarget !== null) {
      await page.evaluate((t) => {
        const v = document.querySelector("video.html5-main-video");
        if (v) {
          v.muted = true;
          v.currentTime = t;
          v.play().catch(() => {});
        }
      }, seekTarget);
      await page.waitForTimeout(1500);
    }

    const button = page.locator(".sponsor-skip-button");
    const isVisible = await button
      .evaluate((el) => !el.classList.contains("sponsor-skip-hidden"))
      .catch(() => false);
    state.buttonAppeared = isVisible;

    if (isVisible) {
      const beforeTime = await page.evaluate(() => document.querySelector("video.html5-main-video")?.currentTime || 0);
      await button.click();
      await page.waitForTimeout(600);
      const afterTime = await page.evaluate(() => document.querySelector("video.html5-main-video")?.currentTime || 0);
      state.jumpFrom = Number(beforeTime.toFixed(1));
      state.jumpTo = Number(afterTime.toFixed(1));
      state.clickJumped = afterTime > beforeTime + 3;
    }
  } finally {
    page.off("console", onConsole);
    page.off("response", onResponse);
  }

  return state;
}

async function main() {
  const options = parseArgs(process.argv);
  if (!fs.existsSync(path.join(options.extensionDir, "manifest.json"))) {
    throw new Error(`No manifest.json in ${options.extensionDir}`);
  }

  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "sponsor-skip-pw-"));
  let context;
  try {
    context = await chromium.launchPersistentContext(userDataDir, {
      headless: false,
      args: [
        `--disable-extensions-except=${options.extensionDir}`,
        `--load-extension=${options.extensionDir}`,
      ],
    });

    const page = context.pages()[0] || (await context.newPage());
    const results = [];

    for (const video of options.videos) {
      console.log(`Testing ${video.id}...`);
      const res = await testVideo(context, page, video, options);
      results.push(res);
      console.log(JSON.stringify(res));
      if (res.blocked) {
        console.error(`STOPPED immediately due to block on ${video.id}: ${res.blocked}`);
        process.exitCode = 2;
        break;
      }
    }

    console.log("\nSummary:");
    console.table(
      results.map((r) => ({
        videoId: r.videoId,
        captions: r.captionsIntercepted ? `${r.captionSource} (${r.captionStatus || "ok"})` : "no",
        backend: r.backendMethod,
        button: r.buttonAppeared,
        jumped: r.clickJumped ? `${r.jumpFrom}s -> ${r.jumpTo}s` : false,
        blocked: r.blocked || "-",
      }))
    );
  } finally {
    if (context) {
      await context.close();
    }
    fs.rmSync(userDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
