const rt = require("../tflite/runtime");
const { runTFLiteModel } = rt;
const runCtcWindow = typeof rt.runCtcWindow === "function" ? rt.runCtcWindow : null;
const { prepareLineWindow } = require("../image/ops");
const { CTC_BLANK_ID } = require("../proto/labelmap");

function recognizeLine(convModel, lstmModel, labelMap, gray, width, height) {
  const windows = prepareLineWindow(gray, width, height, 112, 24);
  const windowTexts = [];
  const confidences = [];
  const useNativeCtc = runCtcWindow && convModel.nativeId != null && lstmModel.nativeId != null;

  for (let wIdx = 0; wIdx < windows.length; wIdx++) {
    const win = windows[wIdx];
    const startT = wIdx > 0 ? 4 : 0;
    const endT = wIdx < windows.length - 1 ? 25 : 28;
    const chars = [];
    const stepProbs = [];
    let prevIdx = -1;

    if (useNativeCtc) {
      const ctc = runCtcWindow(convModel.nativeId, lstmModel.nativeId, win, startT, endT);
      if (ctc) {
        const { indices, probs } = ctc;
        for (let t = 0; t < indices.length; t++) {
          const bestIdx = indices[t];
          if (bestIdx !== prevIdx) {
            if (t >= startT && labelMap.has(bestIdx)) {
              chars.push(labelMap.get(bestIdx));
              stepProbs.push(probs[t]);
            }
            prevIdx = bestIdx;
          }
        }
        windowTexts.push(chars.join(""));
        if (stepProbs.length > 0) {
          let sum = 0;
          for (let i = 0; i < stepProbs.length; i++) sum += stepProbs[i];
          confidences.push(sum / stepProbs.length);
        }
        continue;
      }
    }

    const convVals = runTFLiteModel(convModel, { [convModel.inputs[0]]: win });
    const convOut = convVals[convModel.outputs[0]];

    let c0 = new Float32Array(96);
    let h0 = new Float32Array(96);
    let c1 = new Float32Array(96);
    let h1 = new Float32Array(96);

    for (let t = 0; t < endT; t++) {
      const feat = convOut.subarray(t * 384, (t + 1) * 384);
      const scaled = new Float32Array(384);
      for (let i = 0; i < 384; i++) {
        scaled[i] = feat[i] / 3.0 - 1.0;
      }

      const lstmVals = runTFLiteModel(lstmModel, {
        [lstmModel.inputs[0]]: scaled,
        [lstmModel.inputs[1]]: c0,
        [lstmModel.inputs[2]]: h0,
        [lstmModel.inputs[3]]: c1,
        [lstmModel.inputs[4]]: h1,
      });

      c0 = lstmVals[lstmModel.outputs[1]];
      h0 = lstmVals[lstmModel.outputs[2]];
      c1 = lstmVals[lstmModel.outputs[3]];
      h1 = lstmVals[lstmModel.outputs[4]];

      const probs = lstmVals[lstmModel.outputs[0]];
      let bestIdx = 0;
      let bestP = -1;
      for (let k = 0; k < probs.length; k++) {
        if (probs[k] > bestP) {
          bestP = probs[k];
          bestIdx = k;
        }
      }

      if (bestIdx !== prevIdx) {
        if (t >= startT && labelMap.has(bestIdx)) {
          chars.push(labelMap.get(bestIdx));
          stepProbs.push(bestP);
        }
        prevIdx = bestIdx;
      }
    }

    windowTexts.push(chars.join(""));
    if (stepProbs.length > 0) {
      confidences.push(stepProbs.reduce((a, b) => a + b, 0) / stepProbs.length);
    }
  }

  
  let text = (windowTexts[0] || "").trimStart();
  for (let i = 1; i < windowTexts.length; i++) {
    const next = windowTexts[i];
    if (!next) continue;
    let overlap = 0;
    const maxOv = Math.min(text.length, next.length, 4);
    for (let k = maxOv; k >= 1; k--) {
      if (text.endsWith(next.slice(0, k))) {
        overlap = k;
        break;
      }
    }
    text += next.slice(overlap);
  }

  const confidence = confidences.length > 0
    ? Number((confidences.reduce((a, b) => a + b, 0) / confidences.length).toFixed(4))
    : 0;

  return { text: text.trim(), confidence };
}

module.exports = { recognizeLine };
