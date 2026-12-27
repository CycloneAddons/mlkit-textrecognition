<div align="center">
  <img src="./icon.svg" alt="mlkit-textrecognition logo" width="96" height="96" />
  <h1>mlkit-textrecognition</h1>
  <p>
    <strong>High-performance, 100% offline Google ML Kit Text Recognition for Node.js</strong><br />
    Powered by a custom C++20 Node-API TFLite engine with runtime AVX2/FMA dispatch and 1:1 Android ML Kit multi-script APIs.
  </p>

  [![Node.js >= 18](https://img.shields.io/badge/node-%3E%3D18.0.0-brightgreen.svg)](https://nodejs.org/)
  [![C++20 Node-API](https://img.shields.io/badge/C%2B%2B20-Node--API%20%2B%20AVX2%2FFMA-blue.svg)](src/mlkit_native.cpp)
  [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/CycloneAddons/mlkit-textrecognition/pulls)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
</div>

---

> **Educational & Reverse-Engineering Disclaimer:**  
> This repository is an independent, clean-room reverse-engineering and interoperability study of on-device Google ML Kit text recognition pipelines for **educational and research purposes**. It implements a standalone C++20 TFLite FlatBuffer runtime and JavaScript API without Android/Google Play Services dependencies. Bundled model files in `assets/` originate from public Android Maven `.aar` distributions and remain the property of their respective copyright holders.

---

## Highlights

- **1:1 Android ML Kit Multi-Script API**:
  - `TextRecognizerOptions.DEFAULT_OPTIONS` (Latin — `Latn_ctc`)
  - `ChineseTextRecognizerOptions` (Chinese + Latin — `Hani_ctc`)
  - `KoreanTextRecognizerOptions` (Korean + Latin — `Kore_ctc`)
  - `JapaneseTextRecognizerOptions` (Japanese + Latin — `Jpan_ctc`)
  - `DevanagariTextRecognizerOptions` (Devanagari + Latin — `Deva_ctc`)
- **Zero-Overhead Lazy Script Loading**: `TextRecognition.getClient(options)` loads **only** the requested script's optical CTC models (`conv_model.fb`, `lstm_model.fb`, `LabelMap.pb`), keeping Latin-only memory footprint and startup latency untouched.
- **Compiled C++20 TFLite Engine** ([src/mlkit_native.cpp](src/mlkit_native.cpp)): Executes `.tflite`, `.fb`, `.conv_model`, and `.lstm_model` FlatBuffers directly in native C++ (`im2col` + runtime AVX2/FMA dispatch via `__builtin_cpu_supports`).
- **Thread-Safe (`worker_threads`)**: Model registry protected by `std::mutex` + `std::shared_ptr`.
- **Cross-Platform Image Decoding**: Windows GDI+ (`gdiplus.dll`) on Windows and `stb_image.h` on Linux/macOS/Termux (`png`, `jpg`, `bmp`), with automatic pure-JS fallback.
- **ML Kit Custom Ops Implemented in C++**: `CUSTOM(Bincount)`, `CUSTOM(UnsortedSegmentSum)`, `CUSTOM(NGramHash)`, `CUSTOM(KmeansEmbeddingLookup)`.
- **Android ML Kit-Style Output**: `InputImage.fromFilePath()`, `InputImage.fromGrayBuffer()`, `TextRecognition.getClient()`, `recognizer.process(image)` returning `{ text, blocks: [{ text, boundingBox, lines: [{ text, boundingBox, confidence, recognizedLanguage, elements }] }] }`.

---

## Reverse-Engineered Google ML Kit Text Recognition Architecture

Google ML Kit's on-device Android `.aar` bundles do not ship a single monolithic OCR model. Inspecting the extracted assets reveals a **multi-stage neural pipeline** (`taser` + `gocr` + `aksara`), which this package executes directly in C++20 + Node.js:

```
InputImage (PNG / JPG / Grayscale)
   │
   ▼
[1] Taser RPN Text Detector (rpn_text_detector_mobile_space_to_depth_quantized_mbv2_v1.tflite)
    • Quantized MobileNetV2 + SpaceToDepth backbone
    • Input: [1, 256, 256, 1] grayscale  ──►  Output: [1, 16, 16, 7] region proposals
    • Extracts line bounding boxes
   │
   ▼
[2] Line Crop & Sliding-Window Preprocessing
    • Crops each detected line and normalizes height to 24px
    • Slices wide lines into overlapping 112×24px windows
   │
   ▼
[3] GOCR Optical Feature Extractor (conv_model.fb)
    • Input: [1, 112, 24, 1]  ──►  Output: [1, 28, 6, 64] feature sequence (28 timesteps × 384 features)
   │
   ▼
[4] Stateful 2-Layer Optical LSTM + CTC Head (lstm_model.fb)
    • Per-timestep inputs: [1, 384] features + 4 hidden/cell state tensors ([1, 128] each)
    • Outputs: per-script character logits + updated LSTM states
      - Latn_ctc: 435 labels  |  Hani_ctc: 7,081 labels  |  Kore_ctc: 2,977 labels
      - Jpan_ctc: 3,665 labels | Deva_ctc: 306 labels
   │
   ▼
[5] Protobuf LabelMap & Seam-Aware Greedy CTC Decoder (LabelMap.pb)
    • Decodes raw FlatBuffer/Protobuf char IDs, collapses CTC blanks/repeats,
      and stitches overlapping 112px window boundaries without duplicate characters
   │
   ▼
Text { text, blocks: [ { text, boundingBox, lines: [ { text, boundingBox, confidence, recognizedLanguage, elements } ] } ] }
```

### Additional ML Kit Models Audited in `assets/`
- `taser/segmenter/tflite_script_detector_0.3.*` (`conv_model`, `lstm_model`): Optional per-line script identification (`includeScript: true`).
- `gocr/layout/line_splitting_custom_ops/model.tflite` & `line_clustering_custom_ops/model.tflite`: Uses `CUSTOM(Bincount)` and `CUSTOM(UnsortedSegmentSum)`.
- `gocr/gocr_models/line_recognition_legacy_mobile/tflite_langid.tflite`: Uses `CUSTOM(NGramHash)` and `CUSTOM(KmeansEmbeddingLookup)`.

---

## Comparison: `mlkit-textrecognition` vs. Tesseract & Other OCR Engines

| Capability | `mlkit-textrecognition` | Tesseract (`tesseract.js` / CLI) | Cloud Vision APIs |
| :--- | :--- | :--- | :--- |
| **Execution Model** | Native **C++20 Node-API** (`im2col` + AVX2/FMA) | WASM (`tesseract.js`) or external OS binary (`tesseract`) | Remote HTTPS REST/gRPC call |
| **Detection + Recognition** | Neural **RPN MobileNetV2 detector** + **Conv-LSTM CTC** | Classical connected-component / Otsu layout + LSTM line OCR | Server-side large models |
| **Scene / UI / Low-Contrast Text** | Trained on mobile camera, UI screenshots, and natural scenes | Primarily tuned for scanned documents & clean black-on-white pages | Strong, requires network |
| **Privacy & Offline Use** | 100% local, zero network calls | 100% local | Sends images to third-party servers |
| **External Dependencies** | **None** — prebuilt `.node` binaries + bundled `.tflite`/`.fb` models | Requires `traineddata` downloads or system `apt`/`brew` install | API keys, billing, internet access |
| **Multi-Script Support** | Latin, Chinese, Korean, Japanese, Devanagari bundled (`text-recognition-<script>-16.0.1-models`) | Separate `.traineddata` files per language | Many languages |
| **Restricted / Pterodactyl Containers** | Ships `linux-x64` / `win32-x64` prebuilds + pure-JS fallback | Often fails without native `tesseract` binary or high WASM heap | Works if outbound HTTPS allowed |

---

## Cross-Platform & Pterodactyl Panel Support

- **Windows / macOS / Linux / Termux**: `npm install` runs `scripts/postinstall.js`, which checks `prebuilds/<platform>-<arch>/mlkit_native.node` first, then tries `node-gyp rebuild` using `binding.gyp`.
- **Pterodactyl Panel (Node.js-only containers)**: Ships `prebuilds/linux-x64/mlkit_native.node` and `prebuilds/win32-x64/mlkit_native.node`; if no compatible `.node` binary or compiler is present, `mlkit-textrecognition` falls back to its bundled pure-JS TFLite + PNG/PNM runtime (`backend: "js-fallback"`).

---

## Quick Start

### Latin (Default)
```js
const { InputImage, TextRecognition, TextRecognizerOptions } = require("mlkit-textrecognition");

async function run() {
  const image = InputImage.fromFilePath("path/to/image.jpg");
  const recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS);

  const result = await recognizer.process(image);
  console.log(result.text);

  for (const block of result.blocks) {
    console.log("Block:", block.boundingBox, block.text);
    for (const line of block.lines) {
      console.log("  Line:", line.text, "lang:", line.recognizedLanguage, "conf:", line.confidence.toFixed(2));
    }
  }
  recognizer.close();
}

run();
```

### Multi-Script (Chinese, Korean, Japanese, Devanagari — 1:1 Android ML Kit Style)
```js
const {
  InputImage,
  TextRecognition,
  ChineseTextRecognizerOptions,
  KoreanTextRecognizerOptions,
  JapaneseTextRecognizerOptions,
  DevanagariTextRecognizerOptions,
} = require("mlkit-textrecognition");

const image = InputImage.fromFilePath("path/to/screenshot.png");

// Works with either .Builder().build() (1:1 Android ML Kit) or .DEFAULT_OPTIONS
const zhRecognizer = TextRecognition.getClient(new ChineseTextRecognizerOptions.Builder().build());
const koRecognizer = TextRecognition.getClient(KoreanTextRecognizerOptions.DEFAULT_OPTIONS);
const jaRecognizer = TextRecognition.getClient(new JapaneseTextRecognizerOptions.Builder().build());
const hiRecognizer = TextRecognition.getClient(DevanagariTextRecognizerOptions.DEFAULT_OPTIONS);

const zhResult = await zhRecognizer.process(image);
console.log(zhResult.text);
```

---

## Low-Level TFLite & Audit API

```js
const path = require("path");
const { loadModel, runModel, decodeImage, inspectAllModels } = require("mlkit-textrecognition");

const model = loadModel(
  path.join(__dirname, "assets/text-recognition-latin-16.0.1-models/taser/detector/rpn_text_detector_mobile_space_to_depth_quantized_mbv2_v1.tflite")
);
const out = runModel(model.id, { [model.inputs[0].idx]: new Float32Array(256 * 256) });

const report = inspectAllModels(path.join(__dirname, "assets"));
console.log("Total:", report.length, "Runnable:", report.filter((r) => r.runnableInCpp).length);
```

---

## Contributing & Pull Requests

Pull requests are welcome! Especially appreciated:
- Additional TFLite ops in `src/mlkit_native.cpp` (e.g., `SHAPE`, `PACK`, `STRIDED_SLICE`, `GATHER` for full Aksara layout graph execution)
- Prebuilds for `darwin-arm64`, `darwin-x64`, `linux-arm64`, and Android Termux
- SIMD/NEON optimizations and pure-JS fallback parity tests

To contribute:
1. Fork the repository and create a feature branch from `main`.
2. Run the test suite before opening a PR:
   ```bash
   npm test
   ```
3. Keep changes focused, preserve Latin-only startup/memory performance, and open a Pull Request with a clear summary and test output.

---

## Honest Scope & Limitations

- **Layout Grouping**: While `line_splitting_custom_ops` (`Bincount`, `UnsortedSegmentSum`) and `tflite_langid` (`NGramHash`, `KmeansEmbeddingLookup`) load and execute those custom ops in C++, Android's proprietary MediaPipe C++ orchestration (`PageLayoutMutationCalculator` in `libmlkit_google_ocr_pipeline.so`) is not shipped in `.aar` assets. `TextRecognition.process()` therefore groups detected RPN lines into `blocks` and `elements` geometrically.
- **Greedy CTC & Fixed Windows**: Wide lines are processed in overlapping `112px` windows using greedy CTC decoding (no dictionary/beam search), and horizontal text only (no rotation/perspective deskew).
- **Bundled Assets Audit**: `assets/` contains `5` full `text-recognition-<script>-16.0.1-models` directories (`latin`, `chinese`, `korean`, `japanese`, `devanagari`) totaling `52` TFL3 models (`37` runnable end-to-end in C++; `15` layout/langid models require additional `SHAPE`/`PACK`/`STRIDED_SLICE`/`GATHER` ops).

---

## License

MIT License — see [LICENSE](LICENSE) for full details and third-party model asset notices.

## Keywords

`mlkit` · `google-mlkit` · `text-recognition` · `ocr` · `nodejs-ocr` · `offline-ocr` · `tflite` · `tensorflow-lite` · `cpp` · `node-api` · `avx2` · `chinese-ocr` · `korean-ocr` · `japanese-ocr` · `devanagari-ocr` · `latin-ocr` · `tesseract-alternative`
