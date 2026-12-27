const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { encodeGrayPNG } = require("../lib/core/image/png");
const {
  InputImage,
  TextRecognition,
  TextRecognizerOptions,
  ChineseTextRecognizerOptions,
  KoreanTextRecognizerOptions,
  JapaneseTextRecognizerOptions,
  DevanagariTextRecognizerOptions,
  loadModel,
  runModel,
  inspectAllModels,
} = require("../index");

const ASSETS_DIR = path.resolve(__dirname, "..", "assets");
const LATIN_DIR = path.join(ASSETS_DIR, "text-recognition-latin-16.0.1-models");

const FONT5x7 = {
  H: ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
  E: ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
  L: ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
  O: ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
};

function renderWordPNG(word, scale = 4) {
  const width = word.length * 6 * scale + 40;
  const height = 7 * scale + 40;
  const gray = new Uint8Array(width * height).fill(255);
  let x0 = 20;
  for (const ch of word) {
    const g = FONT5x7[ch];
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 5; c++) {
        if (g[r][c] === "1") {
          for (let sy = 0; sy < scale; sy++) {
            for (let sx = 0; sx < scale; sx++) {
              gray[(20 + r * scale + sy) * width + (x0 + c * scale + sx)] = 0;
            }
          }
        }
      }
    }
    x0 += 6 * scale;
  }
  return encodeGrayPNG(width, height, gray);
}

test("native C++ addon loads and executes RPN detector tflite model", () => {
  const rpnPath = path.join(LATIN_DIR, "taser", "detector", "rpn_text_detector_mobile_space_to_depth_quantized_mbv2_v1.tflite");
  const m = loadModel(rpnPath);
  assert.deepEqual(m.inputs[0].shape, [1, 256, 256, 1]);
  assert.deepEqual(m.outputs[0].shape, [1, 16, 16, 7]);
  const out = runModel(m.id, { [m.inputs[0].idx]: new Float32Array(256 * 256) })[m.outputs[0].idx];
  assert.equal(out.length, 16 * 16 * 7);
});

test("native C++ addon loads and runs Aksara custom-op models (Bincount, UnsortedSegmentSum) and langid (NGramHash, KmeansEmbeddingLookup)", () => {
  const split = loadModel(path.join(LATIN_DIR, "gocr/layout/line_splitting_custom_ops/model.tflite"));
  assert.ok(split.ops.includes("CUSTOM(Bincount)"));
  assert.ok(split.ops.includes("CUSTOM(UnsortedSegmentSum)"));

  const cluster = loadModel(path.join(LATIN_DIR, "gocr/layout/line_clustering_custom_ops/model.tflite"));
  assert.ok(cluster.ops.includes("CUSTOM(Bincount)"));
  assert.ok(cluster.ops.includes("CUSTOM(UnsortedSegmentSum)"));

  const langid = loadModel(path.join(LATIN_DIR, "gocr/gocr_models/line_recognition_legacy_mobile/tflite_langid.tflite"));
  assert.ok(langid.ops.includes("CUSTOM(NGramHash)"));
  assert.ok(langid.ops.includes("CUSTOM(KmeansEmbeddingLookup)"));
});

test("Android ML Kit-style InputImage + TextRecognition.getClient().process() returns blocks, lines, and elements", async () => {
  const tmpPng = path.join(os.tmpdir(), `mlkit_test_${Date.now()}.png`);
  fs.writeFileSync(tmpPng, renderWordPNG("HELLO", 4));
  try {
    const img = InputImage.fromFilePath(tmpPng);
    const recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS);
    const res = await recognizer.process(img);
    assert.match(res.text, /HELLO/i);
    assert.ok(Array.isArray(res.blocks) && res.blocks.length > 0);
    const firstLine = res.blocks[0].lines[0];
    assert.ok(typeof firstLine.boundingBox.left === "number");
    assert.ok(Array.isArray(firstLine.elements) && firstLine.elements.length > 0);
    recognizer.close();
  } finally {
    fs.unlinkSync(tmpPng);
  }
});

test("multi-script 1:1 Android ML Kit options (Chinese, Korean, Japanese, Devanagari) load lazily and run", async () => {
  const tmpPng = path.join(os.tmpdir(), `mlkit_multiscript_${Date.now()}.png`);
  fs.writeFileSync(tmpPng, renderWordPNG("HELLO", 4));
  try {
    const img = InputImage.fromFilePath(tmpPng);
    const clients = [
      [TextRecognition.getClient(new ChineseTextRecognizerOptions.Builder().build()), "chinese", "zh"],
      [TextRecognition.getClient(KoreanTextRecognizerOptions.DEFAULT_OPTIONS), "korean", "ko"],
      [TextRecognition.getClient(new JapaneseTextRecognizerOptions.Builder().build()), "japanese", "ja"],
      [TextRecognition.getClient(DevanagariTextRecognizerOptions.DEFAULT_OPTIONS), "devanagari", "hi"],
    ];
    for (const [client, expectedScript, expectedLang] of clients) {
      assert.equal(client.script, expectedScript);
      const res = await client.process(img);
      assert.match(res.text, /HELL[OD0]/i);
      assert.equal(res.blocks[0].lines[0].recognizedLanguage, expectedLang);
      client.close();
    }
  } finally {
    fs.unlinkSync(tmpPng);
  }
});

test("inspectAllModels audits bundled TFL3 models in assets/", () => {
  const report = inspectAllModels(ASSETS_DIR);
  assert.equal(report.length, 52);
  assert.equal(report.filter((r) => r.runnableInCpp).length, 37);
});
