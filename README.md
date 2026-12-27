# mlkit-textrecognition

High-performance **C++20 Node-API (`.node`)** runtime for on-device ML Kit text recognition and TFLite inference in Node.js — featuring an **Android ML Kit-style JS API** (`InputImage`, `TextRecognition.getClient()`, `process()`) backed by compiled C++ execution inside, with bundled model assets in `assets/`.

## Features

- **Compiled C++20 TFLite Engine** ([mlkit_native.cpp](src/mlkit_native.cpp)): Executes `.tflite`, `.fb`, `.conv_model`, and `.lstm_model` FlatBuffers directly in native C++ (`im2col` + runtime AVX2/FMA dispatch).
- **Thread-Safe (`worker_threads`)**: Model registry protected by `std::mutex` + `std::shared_ptr`.
- **Cross-Platform Image Decoding**: Windows GDI+ (`gdiplus.dll`) on Windows and `stb_image.h` on Linux/macOS/Termux (`png`, `jpg`, `bmp`), with automatic pure-JS fallback.
- **ML Kit Custom Ops Implemented in C++**: `CUSTOM(Bincount)`, `CUSTOM(UnsortedSegmentSum)`, `CUSTOM(NGramHash)`, `CUSTOM(KmeansEmbeddingLookup)`.
- **Android ML Kit-Style JS API**: `InputImage.fromFilePath()`, `InputImage.fromGrayBuffer()`, `TextRecognition.getClient()`, `recognizer.process(image)` returning `{ text, blocks: [{ text, boundingBox, lines: [{ text, boundingBox, confidence, recognizedLanguage, elements }] }] }`.

## Cross-Platform & Pterodactyl Panel Support

- **Windows / macOS / Linux / Termux**: `npm install` runs `scripts/postinstall.js`, which checks `prebuilds/<platform>-<arch>/mlkit_native.node` first, then tries `node-gyp rebuild` using `binding.gyp`.
- **Pterodactyl Panel (Node.js-only containers)**: Ships `prebuilds/linux-x64/mlkit_native.node` and `prebuilds/win32-x64/mlkit_native.node`; if no compatible `.node` binary or compiler is present, `mlkit-textrecognition` falls back to its bundled pure-JS TFLite + PNG/PNM runtime (`backend: "js-fallback"`).

## Quick Start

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
      console.log("  Line:", line.text, "conf:", line.confidence.toFixed(2));
    }
  }
  recognizer.close();
}

run();
```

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

## Honest Scope & Limitations

- **Layout Grouping**: While `line_splitting_custom_ops` (`Bincount`, `UnsortedSegmentSum`) and `tflite_langid` (`NGramHash`, `KmeansEmbeddingLookup`) load and execute those custom ops in C++, Android's proprietary MediaPipe C++ orchestration (`PageLayoutMutationCalculator` in `libmlkit_google_ocr_pipeline.so`) is not shipped in `.aar` assets. `TextRecognition.process()` therefore groups detected RPN lines into `blocks` and `elements` geometrically.
- **Greedy CTC & Fixed Windows**: Wide lines are processed in overlapping `112px` windows using greedy CTC decoding (no dictionary/beam search), and horizontal text only (no rotation/perspective deskew).
- **Bundled Assets Audit**: `assets/` contains `8` TFL3 models (`5` runnable end-to-end in C++; `3` layout/langid models require additional `SHAPE`/`PACK`/`STRIDED_SLICE`/`GATHER` ops).
