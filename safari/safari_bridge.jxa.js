// Long-running Safari bridge for the Sponsor Skip Safari companion.
//
// Started once by sponsor_skip_safari.py as `osascript -l JavaScript <this file>`.
// "JXA" = JavaScript for Automation: the same Apple Events as AppleScript, but in JS.
//
// Why one long-running process instead of one `osascript` call per poll:
// starting osascript costs ~80-100 ms CPU each time; a request to this already
// running process costs ~10 ms, which keeps the idle CPU use well below 1 %.
//
// Protocol: Python writes one JSON object per line on stdin, we answer with
// exactly one JSON line on stdout. EOF on stdin = exit.
//   {"op":"list"}                                -> {ok, running, windows:[{id, urls:[...]}]}
//   {"op":"js", window, tab, url, code}          -> {ok, running, result} | {ok:false, kind:"tab_changed"}
// Errors come back as {ok:false, error, number} instead of crashing the loop.

ObjC.import("Foundation");

var stdinHandle = $.NSFileHandle.fileHandleWithStandardInput;
var stdoutHandle = $.NSFileHandle.fileHandleWithStandardOutput;
var pendingText = "";

function readLine() {
  while (true) {
    var newlineIndex = pendingText.indexOf("\n");
    if (newlineIndex >= 0) {
      var line = pendingText.slice(0, newlineIndex);
      pendingText = pendingText.slice(newlineIndex + 1);
      return line;
    }
    // availableData blocks until bytes arrive, so the idle loop uses no CPU.
    var data = stdinHandle.availableData;
    // Number(...) because data.length is a bridged ObjC value, not a JS number.
    if (Number(data.length) === 0) {
      return null;
    }
    pendingText += $.NSString.alloc.initWithDataEncoding(data, $.NSUTF8StringEncoding).js;
  }
}

function writeAnswer(answer) {
  var text = JSON.stringify(answer) + "\n";
  stdoutHandle.writeData($(text).dataUsingEncoding($.NSUTF8StringEncoding));
}

var safari = Application("Safari");

function listTabs() {
  // Two bulk Apple Events (all window ids, all tab URLs) instead of one per tab.
  var windowIds = safari.windows.id();
  // Re-check between the two events so a Cmd-Q in between cannot relaunch Safari.
  if (!safari.running()) {
    return { ok: true, running: false };
  }
  var urlsPerWindow = safari.windows.tabs.url();
  if (windowIds.length !== urlsPerWindow.length) {
    // A window opened/closed between the two calls; the next poll will be consistent.
    return { ok: true, running: true, windows: [] };
  }
  var windows = [];
  for (var i = 0; i < windowIds.length; i += 1) {
    windows.push({ id: windowIds[i], urls: urlsPerWindow[i] || [] });
  }
  return { ok: true, running: true, windows: windows };
}

// Apple Event error numbers for "object does not exist" / "invalid index":
// the tab or window was closed between our "list" and this command.
var GONE_ERRORS = [-1728, -1719];

function runJavaScript(command) {
  var tab;
  var currentUrl;
  try {
    tab = safari.windows.byId(command.window).tabs[command.tab - 1];
    currentUrl = tab.url();
  } catch (error) {
    if (GONE_ERRORS.indexOf(error.errorNumber) >= 0) {
      return { ok: false, kind: "tab_changed", url: null };
    }
    throw error;
  }
  // Tab indexes shift when tabs close or move: only run code in the tab we meant.
  if (command.url && currentUrl !== command.url) {
    return { ok: false, kind: "tab_changed", url: currentUrl };
  }
  // Safari may have quit since the check at the top of the loop; any further
  // Apple Event would launch it again, so check right before the expensive call.
  if (!safari.running()) {
    return { ok: true, running: false };
  }
  var result = safari.doJavaScript(command.code, { in: tab });
  return { ok: true, running: true, result: result === undefined ? null : result };
}

while (true) {
  var line = readLine();
  if (line === null) {
    break;
  }
  if (line.trim() === "") {
    continue;
  }
  var answer;
  try {
    var command = JSON.parse(line);
    // running() never launches Safari; every other call would start it.
    if (!safari.running()) {
      answer = { ok: true, running: false };
    } else if (command.op === "list") {
      answer = listTabs();
    } else if (command.op === "js") {
      answer = runJavaScript(command);
    } else {
      answer = { ok: false, error: "unknown op: " + command.op };
    }
  } catch (error) {
    answer = { ok: false, error: String(error), number: error.errorNumber === undefined ? null : error.errorNumber };
  }
  writeAnswer(answer);
}
