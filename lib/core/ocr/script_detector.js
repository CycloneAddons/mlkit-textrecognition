const { runTFLiteModel } = require("../tflite/runtime");
const { prepareLineWindow } = require("../image/ops");

function detectScript(scriptConvModel, scriptLstmModel, gray, width, height) {
  const [win] = prepareLineWindow(gray, width, height, 112, 24);
  const convVals = runTFLiteModel(scriptConvModel, { [scriptConvModel.inputs[0]]: win });
  const convOut = convVals[scriptConvModel.outputs[0]]; 

  let c0 = new Float32Array(64);
  let h0 = new Float32Array(64);
  let c1 = new Float32Array(64);
  let h1 = new Float32Array(64);
  let lastOut = null;

  for (let t = 0; t < 28; t++) {
    const feat = convOut.subarray(t * 384, (t + 1) * 384);
    const scaled = new Float32Array(384);
    for (let i = 0; i < 384; i++) scaled[i] = feat[i] / 3.0 - 1.0;

    const lstmVals = runTFLiteModel(scriptLstmModel, {
      [scriptLstmModel.inputs[0]]: scaled,
      [scriptLstmModel.inputs[1]]: c0,
      [scriptLstmModel.inputs[2]]: h0,
      [scriptLstmModel.inputs[3]]: c1,
      [scriptLstmModel.inputs[4]]: h1,
    });
    c0 = lstmVals[scriptLstmModel.outputs[1]];
    h0 = lstmVals[scriptLstmModel.outputs[2]];
    c1 = lstmVals[scriptLstmModel.outputs[3]];
    h1 = lstmVals[scriptLstmModel.outputs[4]];
    lastOut = lstmVals[scriptLstmModel.outputs[0]]; 
  }

  let topClass = 0;
  let topProb = -1;
  for (let i = 0; i < lastOut.length; i++) {
    if (lastOut[i] > topProb) {
      topProb = lastOut[i];
      topClass = i;
    }
  }
  return { topClass, topProb: Number(topProb.toFixed(4)), numClasses: lastOut.length };
}

module.exports = { detectScript };
