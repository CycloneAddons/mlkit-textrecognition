const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");

const root = path.resolve(__dirname, "..");
const prebuildPath = path.join(root, "prebuilds", `${process.platform}-${process.arch}`, "mlkit_native.node");
const buildPath = path.join(root, "build", "mlkit_native.node");
const gypBuildPath = path.join(root, "build", "Release", "mlkit_native.node");

if (fs.existsSync(prebuildPath) || fs.existsSync(buildPath) || fs.existsSync(gypBuildPath)) {
  process.exit(0);
}

try {
  const cmd = process.platform === "win32" ? "node-gyp.cmd" : "node-gyp";
  execFileSync(cmd, ["rebuild"], { cwd: root, stdio: "inherit" });
} catch {
  console.warn("[mlkit-native-cpp] No C++ build toolchain available; using pure-JS fallback runtime.");
}
