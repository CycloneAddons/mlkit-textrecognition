const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const root = __dirname;
const buildDir = path.join(root, "build");
fs.mkdirSync(buildDir, { recursive: true });

const gpp = fs.existsSync("C:\\msys64\\ucrt64\\bin\\g++.exe") ? "C:\\msys64\\ucrt64\\bin\\g++.exe" : "g++";
const nodeInc = path.join(root, "deps", "node", "include", "node");
const nodeLib = path.join(root, "deps", "node", "node.lib");
const srcFile = path.join(root, "src", "mlkit_native.cpp");
const outFile = path.join(buildDir, "mlkit_native.node");

const args = [
  "-O3",
  "-std=c++20",
  "-march=native",
  "-ffast-math",
  "-shared",
  "-DBUILDING_NODE_EXTENSION",
  `-I${nodeInc}`,
  srcFile,
  nodeLib,
  "-lgdiplus",
  "-lole32",
  "-static",
  "-o",
  outFile,
];

console.log("Compiling mlkit_native.node with:", gpp);
const t0 = Date.now();
execFileSync(gpp, args, {
  env: { ...process.env, PATH: `C:\\msys64\\ucrt64\\bin;${process.env.PATH}` },
  stdio: "inherit",
});
console.log(`Built ${outFile} in ${Date.now() - t0} ms`);
