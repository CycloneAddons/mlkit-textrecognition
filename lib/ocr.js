const fs = require("fs");
const path = require("path");
const { loadTFLiteModel: loadFlatMeta } = require("./core/tflite/flatbuffer");
const { loadLabelMap } = require("./core/proto/labelmap");
const { cropGray } = require("./core/image/ops");

module.exports = function createMlkitApi({ loadModel, runModel, decodeImage, IMPLEMENTED_OPS }) {
  
  const rtPath = require.resolve("./core/tflite/runtime.js");
  require.cache[rtPath] = {
    id: rtPath,
    filename: rtPath,
    loaded: true,
    exports: {
      runTFLiteModel: (model, inputMap) => runModel(model.nativeId, inputMap),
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

  const TextRecognizerOptions = { DEFAULT_OPTIONS: { script: "latin" } };

  const TextRecognition = {
    getClient(options = {}) {
      const modelsDir = options.modelsDir || resolveDefaultLatinDir();
      const scoreThreshold = options.scoreThreshold ?? 0.55;
      const includeScript = Boolean(options.includeScript);

      const detectorModel = loadNativeMeta(
        path.join(modelsDir, "taser/detector/rpn_text_detector_mobile_space_to_depth_quantized_mbv2_v1.tflite")
      );
      const ctcConvModel = loadNativeMeta(
        path.join(modelsDir, "gocr/gocr_models/line_recognition_legacy_mobile/Latn_ctc/optical/conv_model.fb")
      );
      const ctcLstmModel = loadNativeMeta(
        path.join(modelsDir, "gocr/gocr_models/line_recognition_legacy_mobile/Latn_ctc/optical/lstm_model.fb")
      );
      const labelMap = loadLabelMap(
        path.join(modelsDir, "gocr/gocr_models/line_recognition_legacy_mobile/Latn_ctc/optical/assets.extra/LabelMap.pb")
      );

      let scriptConvModel = null;
      let scriptLstmModel = null;
      if (includeScript) {
        scriptConvModel = loadNativeMeta(path.join(modelsDir, "taser/segmenter/tflite_script_detector_0.3.conv_model"));
        scriptLstmModel = loadNativeMeta(path.join(modelsDir, "taser/segmenter/tflite_script_detector_0.3.lstm_model"));
      }

      return {
        async process(inputImage) {
          const detected = detectTextLines(detectorModel, inputImage.gray, inputImage.width, inputImage.height, {
            scoreThreshold,
          });
          const lines = [];
          for (const det of detected) {
            const box = det.box;
            const crop = cropGray(inputImage.gray, inputImage.width, inputImage.height, box.x, box.y, box.width, box.height);
            const rec = recognizeLine(ctcConvModel, ctcLstmModel, labelMap, crop.gray, crop.width, crop.height);
            if (!rec.text) continue;
            const entry = { text: rec.text, confidence: rec.confidence, box };
            if (includeScript && scriptConvModel && scriptLstmModel) {
              entry.script = detectScript(scriptConvModel, scriptLstmModel, crop.gray, crop.width, crop.height).script;
            }
            lines.push(entry);
          }
          const blocks = groupLinesIntoBlocks(lines);
          return { text: blocks.map((b) => b.text).join("\n"), blocks };
        },
        close() {},
      };
    },
  };

  return { InputImage, TextRecognition, TextRecognizerOptions, DEFAULT_LATIN_MODELS_DIR: resolveDefaultLatinDir() };
};
