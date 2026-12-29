const fs = require("fs");
const path = require("path");
const { loadTFLiteModel: loadFlatMeta } = require("./lib/core/tflite/flatbuffer");
const { runTFLiteModel: runJsModel, SUPPORTED_OPS: JS_OPS } = require("./lib/core/tflite/runtime");
const { loadImageChannels: loadJsImageChannels } = require("./lib/core/image/png");

function tryLoadNativeAddon() {
  if (process.env.MLKIT_FORCE_JS_FALLBACK === "1") return null;
  const candidates = [
    path.join(__dirname, "prebuilds", `${process.platform}-${process.arch}`, "mlkit_native.node"),
    path.join(__dirname, "build", "mlkit_native.node"),
    path.join(__dirname, "build", "Release", "mlkit_native.node"),
  ];
  for (const p of candidates) {
    if (!fs.existsSync(p)) continue;
    try {
      return require(p);
    } catch {
      
    }
  }
  return null;
}

const native = tryLoadNativeAddon();
const backend = native ? "native-cpp" : "js-fallback";

const IMPLEMENTED_OPS = native
  ? new Set([
      "ADD",
      "AVERAGE_POOL_2D",
      "CAST",
      "CONCATENATION",
      "CONV_2D",
      "DEPTHWISE_CONV_2D",
      "DEQUANTIZE",
      "EXP",
      "FULLY_CONNECTED",
      "HARD_SWISH",
      "LOGISTIC",
      "LSTM",
      "MAX_POOL_2D",
      "MEAN",
      "MUL",
      "QUANTIZE",
      "RELU",
      "RELU6",
      "RESHAPE",
      "SOFTMAX",
      "SPACE_TO_DEPTH",
      "CUSTOM(Bincount)",
      "CUSTOM(UnsortedSegmentSum)",
      "CUSTOM(NGramHash)",
      "CUSTOM(KmeansEmbeddingLookup)",
    ])
  : JS_OPS;

const jsModels = new Map();
let nextJsId = 1;

function loadModel(modelPath) {
  const abs = path.resolve(modelPath);
  if (native) return native.loadModel(abs);
  const m = loadFlatMeta(abs);
  const id = nextJsId++;
  jsModels.set(id, m);
  return {
    id,
    inputs: m.inputs.map((i) => ({ idx: i, shape: m.tensors[i].shape, typeId: m.tensors[i].typeId })),
    outputs: m.outputs.map((o) => ({ idx: o, shape: m.tensors[o].shape, typeId: m.tensors[o].typeId })),
    ops: m.ops.map((o) => o.op),
  };
}

function freeModel(modelId) {
  if (native && typeof native.freeModel === "function") return native.freeModel(modelId);
  return jsModels.delete(modelId);
}

function runModel(modelId, inputMap) {
  if (native) return native.runModel(modelId, inputMap);
  const m = jsModels.get(modelId);
  if (!m) throw new Error(`Unknown JS fallback model id: ${modelId}`);
  const vals = runJsModel(m, inputMap);
  const out = {};
  for (const idx of m.outputs) out[idx] = vals[idx];
  return out;
}

function runModelSingle(modelId, inputFloat32) {
  if (native && typeof native.runModelSingle === "function") {
    return native.runModelSingle(modelId, inputFloat32);
  }
  return null;
}

function runCtcWindow(convId, lstmId, inputFloat32, startT, endT) {
  if (native && typeof native.runCtcWindow === "function") {
    return native.runCtcWindow(convId, lstmId, inputFloat32, startT, endT);
  }
  return null;
}

function decodeImage(imagePath) {
  const abs = path.resolve(imagePath);
  if (native) {
    return native.decodeImage(abs);
  }
  return loadJsImageChannels(abs);
}

function inspectAllModels(rootDir) {
  const results = [];
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (/\.(tflite|fb|conv_model|lstm_model|tfl)$/i.test(entry.name)) {
        try {
          const head = Buffer.alloc(8);
          const fd = fs.openSync(full, "r");
          const bytesRead = fs.readSync(fd, head, 0, 8, 0);
          fs.closeSync(fd);
          if (bytesRead < 8 || head.subarray(4, 8).toString("ascii") !== "TFL3") continue;

          const m = loadModel(full);
          const uniqueOps = [...new Set(m.ops)];
          const missingOps = uniqueOps.filter((op) => !IMPLEMENTED_OPS.has(op));
          const customOps = uniqueOps.filter((op) => op.startsWith("CUSTOM("));
          // Release native model immediately to avoid leaking all 52 models in RAM
          freeModel(m.id);
          results.push({
            path: path.relative(rootDir, full),
            id: m.id,
            inputs: m.inputs.map((i) => i.shape),
            outputs: m.outputs.map((o) => o.shape),
            opCount: m.ops.length,
            customOps,
            missingOps,
            runnableInCpp: missingOps.length === 0,
          });
        } catch (err) {
          results.push({
            path: path.relative(rootDir, full),
            error: err.message,
            runnableInCpp: false,
          });
        }
      }
    }
  }
  walk(path.resolve(rootDir));
  return results;
}

const {
  InputImage,
  TextRecognition,
  TextRecognizerOptions,
  ChineseTextRecognizerOptions,
  KoreanTextRecognizerOptions,
  JapaneseTextRecognizerOptions,
  DevanagariTextRecognizerOptions,
  DEFAULT_LATIN_MODELS_DIR,
} = require("./lib/ocr")(
  { loadModel, freeModel, runModel, runModelSingle, runCtcWindow, decodeImage, backend, IMPLEMENTED_OPS }
);

module.exports = {
  backend,
  IMPLEMENTED_OPS,
  DEFAULT_LATIN_MODELS_DIR,
  InputImage,
  TextRecognition,
  TextRecognizerOptions,
  ChineseTextRecognizerOptions,
  KoreanTextRecognizerOptions,
  JapaneseTextRecognizerOptions,
  DevanagariTextRecognizerOptions,
  loadModel,
  freeModel,
  runModel,
  runModelSingle,
  runCtcWindow,
  decodeImage,
  inspectAllModels,
};
