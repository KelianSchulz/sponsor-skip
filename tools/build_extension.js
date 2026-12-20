#!/usr/bin/env node
/**
 * Build the Chrome Web Store package in dist/store/ and dist/sponsor-skip-store.zip.
 *
 * Differences from the development extension/ folder:
 *   - Strips host_permissions (http://localhost:8000/*) from manifest.json
 *   - Sets USE_LOCAL_BACKEND = false in background.js
 *   - Excludes extension/tests/
 */

const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const ROOT_DIR = path.resolve(__dirname, "..");
const SRC_DIR = path.join(ROOT_DIR, "extension");
const DIST_DIR = path.join(ROOT_DIR, "dist");
const STORE_DIR = path.join(DIST_DIR, "store");
const ZIP_PATH = path.join(DIST_DIR, "sponsor-skip-store.zip");

function copyDirFiltered(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name === "tests" || entry.name === ".DS_Store") {
      continue;
    }
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      copyDirFiltered(srcPath, destPath);
    } else if (entry.isFile()) {
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

function main() {
  fs.rmSync(STORE_DIR, { recursive: true, force: true });
  fs.rmSync(ZIP_PATH, { force: true });

  copyDirFiltered(SRC_DIR, STORE_DIR);

  // Strip localhost host_permissions for minimal Chrome Web Store permissions.
  const manifestPath = path.join(STORE_DIR, "manifest.json");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  delete manifest.host_permissions;
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n", "utf8");

  // Disable local backend in background.js for store build.
  const bgPath = path.join(STORE_DIR, "background.js");
  const bgSource = fs.readFileSync(bgPath, "utf8");
  const updatedBg = bgSource.replace("const USE_LOCAL_BACKEND = true;", "const USE_LOCAL_BACKEND = false;");
  if (updatedBg === bgSource) {
    throw new Error("Could not find USE_LOCAL_BACKEND = true in background.js");
  }
  fs.writeFileSync(bgPath, updatedBg, "utf8");

  execFileSync("zip", ["-r", "-q", ZIP_PATH, "."], { cwd: STORE_DIR });

  const stats = fs.statSync(ZIP_PATH);
  const sizeMb = (stats.size / (1024 * 1024)).toFixed(2);
  console.log(`Built ${STORE_DIR}`);
  console.log(`Packaged ${ZIP_PATH} (${sizeMb} MB, ${stats.size} bytes)`);
}

main();
