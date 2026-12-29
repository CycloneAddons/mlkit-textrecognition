const fs = require("fs");
const path = require("path");
const { loadTFLiteModel: loadFlatMeta } = require("./core/tflite/flatbuffer");
const { loadLabelMap } = require("./core/proto/labelmap");
const { cropGray } = require("./core/image/ops");

module.exports = function createMlkitApi({ loadModel, freeModel, runModel, runModelSingle, runCtcWindow, decodeImage, IMPLEMENTED_OPS }) {
  
  const rtPath = require.resolve("./core/tflite/runtime.js");
  require.cache[rtPath] = {
    id: rtPath,
    filename: rtPath,
    loaded: true,
    exports: {
      runTFLiteModel: (model, inputMap) => runModel(model.nativeId, inputMap),
      runModelSingle: runModelSingle || null,
      runCtcWindow: runCtcWindow || null,
      SUPPORTED_OPS: IMPLEMENTED_OPS,
    },
  };

  const { detectTextLines } = require("./core/ocr/detector");
  const { recognizeLine } = require("./core/ocr/recognizer");
  const { detectScript } = require("./core/ocr/script_detector");

  function resolveDefaultLatinDir() {
    const candidates = [
      process.env.MLKIT_MODELS_DIR,
      path.resolve(__dirname, "..", "assets", "text-recognition-latin-16.0.1-models"),
      path.resolve(__dirname, "..", "models", "text-recognition-latin-16.0.1-models"),
    ].filter(Boolean);
    return candidates.find((p) => fs.existsSync(p)) || candidates[0];
  }

  function loadNativeMeta(filePath) {
    const abs = path.resolve(filePath);
    const n = loadModel(abs);
    if (n && Array.isArray(n.inputs) && Array.isArray(n.outputs)) {
      const tensors = {};
      const inputs = n.inputs.map((i) => {
        tensors[i.idx] = { shape: i.shape, typeId: i.typeId };
        return i.idx;
      });
      const outputs = n.outputs.map((o) => {
        tensors[o.idx] = { shape: o.shape, typeId: o.typeId };
        return o.idx;
      });
      return { nativeId: n.id, inputs, outputs, tensors };
    }
    const meta = loadFlatMeta(abs);
    meta.nativeId = n.id;
    return meta;
  }

  const InputImage = {
    fromFilePath(imagePath) {
      const decoded = decodeImage(imagePath);
      return {
        width: decoded.width,
        height: decoded.height,
        gray: decoded.gray,
        maxRgb: decoded.maxRgb,
        sourcePath: path.resolve(imagePath),
      };
    },
    fromGrayBuffer(gray, width, height) {
      const buf = gray instanceof Uint8Array ? gray : new Uint8Array(gray);
      return { width, height, gray: buf, maxRgb: buf, sourcePath: null };
    },
  };

  function toBoundingBox(box) {
    return { left: box.x, top: box.y, right: box.x + box.width, bottom: box.y + box.height };
  }

  function groupLinesIntoBlocks(lines) {
    if (lines.length === 0) return [];
    const sorted = [...lines].sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
    const blocks = [];
    for (const line of sorted) {
      const prev = blocks[blocks.length - 1];
      const lineH = Math.max(8, line.box.height);
      if (
        prev &&
        line.box.y - prev.boundingBox.bottom <= lineH * 1.4 &&
        Math.abs(line.box.x - prev.boundingBox.left) <= Math.max(80, lineH * 6)
      ) {
        prev.lines.push(line);
        prev.boundingBox.left = Math.min(prev.boundingBox.left, line.box.x);
        prev.boundingBox.top = Math.min(prev.boundingBox.top, line.box.y);
        prev.boundingBox.right = Math.max(prev.boundingBox.right, line.box.x + line.box.width);
        prev.boundingBox.bottom = Math.max(prev.boundingBox.bottom, line.box.y + line.box.height);
      } else {
        blocks.push({ boundingBox: toBoundingBox(line.box), lines: [line] });
      }
    }
    return blocks.map((b) => ({
      text: b.lines.map((l) => l.text).join("\n"),
      boundingBox: b.boundingBox,
      lines: b.lines.map((l) => ({
        text: l.text,
        boundingBox: toBoundingBox(l.box),
        confidence: l.confidence,
        recognizedLanguage: l.script || "und",
        elements: l.text
          .split(/\s+/)
          .filter(Boolean)
          .map((word) => ({ text: word, boundingBox: toBoundingBox(l.box), confidence: l.confidence })),
      })),
    }));
  }

  const SCRIPT_MAP = {
    latin: { folder: "text-recognition-latin-16.0.1-models", dirName: "Latn_ctc", lang: "la" },
    latn: { folder: "text-recognition-latin-16.0.1-models", dirName: "Latn_ctc", lang: "la" },
    chinese: { folder: "text-recognition-chinese-16.0.1-models", dirName: "Hani_ctc", lang: "zh" },
    hani: { folder: "text-recognition-chinese-16.0.1-models", dirName: "Hani_ctc", lang: "zh" },
    zh: { folder: "text-recognition-chinese-16.0.1-models", dirName: "Hani_ctc", lang: "zh" },
    korean: { folder: "text-recognition-korean-16.0.1-models", dirName: "Kore_ctc", lang: "ko" },
    kore: { folder: "text-recognition-korean-16.0.1-models", dirName: "Kore_ctc", lang: "ko" },
    ko: { folder: "text-recognition-korean-16.0.1-models", dirName: "Kore_ctc", lang: "ko" },
    japanese: { folder: "text-recognition-japanese-16.0.1-models", dirName: "Jpan_ctc", lang: "ja" },
    jpan: { folder: "text-recognition-japanese-16.0.1-models", dirName: "Jpan_ctc", lang: "ja" },
    ja: { folder: "text-recognition-japanese-16.0.1-models", dirName: "Jpan_ctc", lang: "ja" },
    devanagari: { folder: "text-recognition-devanagari-16.0.1-models", dirName: "Deva_ctc", lang: "hi" },
    deva: { folder: "text-recognition-devanagari-16.0.1-models", dirName: "Deva_ctc", lang: "hi" },
    hi: { folder: "text-recognition-devanagari-16.0.1-models", dirName: "Deva_ctc", lang: "hi" },
  };

  function makeScriptOptionsClass(script) {
    const defaultOpts = Object.freeze({ script });
    class ScriptBuilder {
      constructor() {
        this._options = { script };
      }
      setExecutor(executor) {
        this._options.executor = executor;
        return this;
      }
      build() {
        return { ...this._options };
      }
    }
    return {
      DEFAULT_OPTIONS: defaultOpts,
      Builder: ScriptBuilder,
      create: (extra = {}) => ({ ...extra, script }),
    };
  }

  const TextRecognizerOptions = {
    DEFAULT_OPTIONS: Object.freeze({ script: "latin" }),
    LATIN: Object.freeze({ script: "latin" }),
    CHINESE: Object.freeze({ script: "chinese" }),
    KOREAN: Object.freeze({ script: "korean" }),
    JAPANESE: Object.freeze({ script: "japanese" }),
    DEVANAGARI: Object.freeze({ script: "devanagari" }),
    Builder: makeScriptOptionsClass("latin").Builder,
  };

  const ChineseTextRecognizerOptions = makeScriptOptionsClass("chinese");
  const KoreanTextRecognizerOptions = makeScriptOptionsClass("korean");
  const JapaneseTextRecognizerOptions = makeScriptOptionsClass("japanese");
  const DevanagariTextRecognizerOptions = makeScriptOptionsClass("devanagari");

  function resolveScriptModelsDir(scriptSpec, customModelsDir) {
    if (customModelsDir) return customModelsDir;
    if (scriptSpec.folder === "text-recognition-latin-16.0.1-models") {
      return resolveDefaultLatinDir();
    }
    const candidates = [
      path.resolve(__dirname, "..", "assets", scriptSpec.folder),
      path.resolve(__dirname, "..", "models", scriptSpec.folder),
    ];
    return candidates.find((p) => fs.existsSync(p)) || candidates[0];
  }

  const TextRecognition = {
    getClient(options = {}) {
      const scoreThreshold = options.scoreThreshold ?? 0.55;
      const includeScript = Boolean(options.includeScript);
      const rawScript = String(options.script || "latin").toLowerCase();
      const scriptSpec = SCRIPT_MAP[rawScript];
      if (!scriptSpec) {
        throw new Error(`Unsupported ML Kit text recognition script: ${options.script}`);
      }

      const modelsDir = resolveScriptModelsDir(scriptSpec, options.modelsDir);
      const detectorModel = loadNativeMeta(
        path.join(modelsDir, "taser/detector/rpn_text_detector_mobile_space_to_depth_quantized_mbv2_v1.tflite")
      );
      const opticalDir = path.join(modelsDir, "gocr/gocr_models/line_recognition_legacy_mobile", scriptSpec.dirName, "optical");
      const ctcConvModel = loadNativeMeta(path.join(opticalDir, "conv_model.fb"));
      const ctcLstmModel = loadNativeMeta(path.join(opticalDir, "lstm_model.fb"));
      const labelMap = loadLabelMap(path.join(opticalDir, "assets.extra/LabelMap.pb"));

      let scriptConvModel = null;
      let scriptLstmModel = null;
      if (includeScript) {
        scriptConvModel = loadNativeMeta(path.join(modelsDir, "taser/segmenter/tflite_script_detector_0.3.conv_model"));
        scriptLstmModel = loadNativeMeta(path.join(modelsDir, "taser/segmenter/tflite_script_detector_0.3.lstm_model"));
      }

      let closed = false;
      const ownedIds = [detectorModel.nativeId, ctcConvModel.nativeId, ctcLstmModel.nativeId];
      if (scriptConvModel) ownedIds.push(scriptConvModel.nativeId);
      if (scriptLstmModel) ownedIds.push(scriptLstmModel.nativeId);

      return {
        script: rawScript,
        async process(inputImage) {
          if (closed) throw new Error("TextRecognizer client has been closed");
          const detected = detectTextLines(detectorModel, inputImage.gray, inputImage.width, inputImage.height, {
            scoreThreshold,
          });
          const lines = [];
          for (let i = 0; i < detected.length; i++) {
            const box = detected[i].box;
            const crop = cropGray(inputImage.gray, inputImage.width, inputImage.height, box.x, box.y, box.width, box.height);
            const rec = recognizeLine(ctcConvModel, ctcLstmModel, labelMap, crop.gray, crop.width, crop.height);
            if (!rec.text) continue;
            const entry = { text: rec.text, confidence: rec.confidence, box, script: scriptSpec.lang };
            if (includeScript && scriptConvModel && scriptLstmModel) {
              entry.scriptInfo = detectScript(scriptConvModel, scriptLstmModel, crop.gray, crop.width, crop.height);
            }
            lines.push(entry);
          }
          const blocks = groupLinesIntoBlocks(lines);
          return { text: blocks.map((b) => b.text).join("\n"), blocks };
        },
        close() {
          if (closed) return;
          closed = true;
          if (typeof freeModel === "function") {
            for (let i = 0; i < ownedIds.length; i++) freeModel(ownedIds[i]);
          }
        },
      };
    },
  };

  return {
    InputImage,
    TextRecognition,
    TextRecognizerOptions,
    ChineseTextRecognizerOptions,
    KoreanTextRecognizerOptions,
    JapaneseTextRecognizerOptions,
    DevanagariTextRecognizerOptions,
    DEFAULT_LATIN_MODELS_DIR: resolveDefaultLatinDir(),
  };
};
