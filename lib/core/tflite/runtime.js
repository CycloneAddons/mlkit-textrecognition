const SUPPORTED_OPS = new Set([
  "QUANTIZE",
  "DEQUANTIZE",
  "SPACE_TO_DEPTH",
  "CONV_2D",
  "DEPTHWISE_CONV_2D",
  "ADD",
  "CONCATENATION",
  "FULLY_CONNECTED",
  "SOFTMAX",
  "LSTM",
  "MAX_POOL_2D",
  "MEAN",
]);

function applyActivationAndRange(val, act, outTensor) {
  if (act === 1) val = val < 0 ? 0 : val; 
  else if (act === 3) val = val < 0 ? 0 : (val > 6 ? 6 : val); 
  
  if (outTensor.typeId === 3 && outTensor.zps[0] === 0 && Math.abs(outTensor.scales[0] * 255 - 6) < 0.05) {
    if (val < 0) val = 0;
    else if (val > 6) val = 6;
  }
  return val;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function runTFLiteModel(model, inputMap) {
  const unsupported = model.ops.filter((o) => !SUPPORTED_OPS.has(o.op));
  if (unsupported.length > 0) {
    const names = [...new Set(unsupported.map((o) => o.op))];
    throw new Error(`Model ${model.filePath} contains unsupported ops: ${names.join(", ")}`);
  }

  const vals = model.tensors.map((t) =>
    t.data ? new Float32Array(t.data) : new Float32Array(t.shape.reduce((a, b) => a * b, 1))
  );
  for (const [ti, arr] of Object.entries(inputMap)) {
    vals[Number(ti)].set(arr);
  }

  for (const node of model.ops) {
    const tIn = node.inputs.map((i) => (i >= 0 ? model.tensors[i] : null));
    const tOut = node.outputs.map((i) => model.tensors[i]);
    const vIn = node.inputs.map((i) => (i >= 0 ? vals[i] : null));
    const vOut = node.outputs.map((i) => vals[i]);

    if (node.op === "QUANTIZE" || node.op === "DEQUANTIZE") {
      vOut[0].set(vIn[0]);
    } else if (node.op === "SPACE_TO_DEPTH") {
      const [B, H, W, C] = tIn[0].shape;
      const bs = node.opts.blockSize;
      const Ho = H / bs;
      const Wo = W / bs;
      const Co = C * bs * bs;
      const src = vIn[0];
      const dst = vOut[0];
      for (let b = 0; b < B; b++) {
        for (let h = 0; h < H; h++) {
          const ho = Math.floor(h / bs);
          const bh = h % bs;
          for (let w = 0; w < W; w++) {
            const wo = Math.floor(w / bs);
            const bw = w % bs;
            const sBase = ((b * H + h) * W + w) * C;
            const dBase = ((b * Ho + ho) * Wo + wo) * Co + (bh * bs + bw) * C;
            for (let c = 0; c < C; c++) dst[dBase + c] = src[sBase + c];
          }
        }
      }
    } else if (node.op === "CONV_2D") {
      const [B, H, W, Cin] = tIn[0].shape;
      const [Cout, Kh, Kw] = tIn[1].shape;
      const [, Ho, Wo] = tOut[0].shape;
      const { sh, sw, pad, act } = node.opts;
      const padH = pad === 0 ? Math.max(0, (Ho - 1) * sh + Kh - H) : 0;
      const padW = pad === 0 ? Math.max(0, (Wo - 1) * sw + Kw - W) : 0;
      const padTop = Math.floor(padH / 2);
      const padLeft = Math.floor(padW / 2);
      const src = vIn[0], wt = vIn[1], bias = vIn[2], dst = vOut[0];
      const acc = new Float32Array(Cout);
      const fStride = Kh * Kw * Cin;
      for (let b = 0; b < B; b++) {
        for (let ho = 0; ho < Ho; ho++) {
          for (let wo = 0; wo < Wo; wo++) {
            if (bias) acc.set(bias);
            else acc.fill(0);
            for (let kh = 0; kh < Kh; kh++) {
              const hi = ho * sh + kh - padTop;
              if (hi < 0 || hi >= H) continue;
              const rowOff = (b * H + hi) * W;
              const kRow = kh * Kw;
              for (let kw = 0; kw < Kw; kw++) {
                const wi = wo * sw + kw - padLeft;
                if (wi < 0 || wi >= W) continue;
                const sBase = (rowOff + wi) * Cin;
                const fOff = (kRow + kw) * Cin;
                if (Cin === 1) {
                  const s0 = src[sBase];
                  for (let co = 0; co < Cout; co++) acc[co] += s0 * wt[co * fStride + fOff];
                } else if ((Cin & 3) === 0) {
                  for (let co = 0; co < Cout; co++) {
                    let sum = 0;
                    const fBase = co * fStride + fOff;
                    for (let ci = 0; ci < Cin; ci += 4) {
                      sum +=
                        src[sBase + ci] * wt[fBase + ci] +
                        src[sBase + ci + 1] * wt[fBase + ci + 1] +
                        src[sBase + ci + 2] * wt[fBase + ci + 2] +
                        src[sBase + ci + 3] * wt[fBase + ci + 3];
                    }
                    acc[co] += sum;
                  }
                } else {
                  for (let co = 0; co < Cout; co++) {
                    let sum = 0;
                    const fBase = co * fStride + fOff;
                    for (let ci = 0; ci < Cin; ci++) sum += src[sBase + ci] * wt[fBase + ci];
                    acc[co] += sum;
                  }
                }
              }
            }
            const dBase = ((b * Ho + ho) * Wo + wo) * Cout;
            for (let co = 0; co < Cout; co++) {
              dst[dBase + co] = applyActivationAndRange(acc[co], act, tOut[0]);
            }
          }
        }
      }
    } else if (node.op === "DEPTHWISE_CONV_2D") {
      const [B, H, W, Cin] = tIn[0].shape;
      const [, Kh, Kw, Cout] = tIn[1].shape;
      const [, Ho, Wo] = tOut[0].shape;
      const { sh, sw, pad, act } = node.opts;
      const padH = pad === 0 ? Math.max(0, (Ho - 1) * sh + Kh - H) : 0;
      const padW = pad === 0 ? Math.max(0, (Wo - 1) * sw + Kw - W) : 0;
      const padTop = Math.floor(padH / 2);
      const padLeft = Math.floor(padW / 2);
      const src = vIn[0], wt = vIn[1], bias = vIn[2], dst = vOut[0];
      for (let b = 0; b < B; b++) {
        for (let ho = 0; ho < Ho; ho++) {
          for (let wo = 0; wo < Wo; wo++) {
            const dBase = ((b * Ho + ho) * Wo + wo) * Cout;
            for (let c = 0; c < Cout; c++) {
              let sum = bias ? bias[c] : 0;
              for (let kh = 0; kh < Kh; kh++) {
                const hi = ho * sh + kh - padTop;
                if (hi < 0 || hi >= H) continue;
                for (let kw = 0; kw < Kw; kw++) {
                  const wi = wo * sw + kw - padLeft;
                  if (wi < 0 || wi >= W) continue;
                  sum += src[((b * H + hi) * W + wi) * Cin + c] * wt[(kh * Kw + kw) * Cout + c];
                }
              }
              dst[dBase + c] = applyActivationAndRange(sum, act, tOut[0]);
            }
          }
        }
      }
    } else if (node.op === "ADD") {
      const a = vIn[0], b = vIn[1], dst = vOut[0];
      for (let i = 0; i < dst.length; i++) {
        dst[i] = applyActivationAndRange(a[i] + b[i], node.opts.act, tOut[0]);
      }
    } else if (node.op === "CONCATENATION") {
      let off = 0;
      const dst = vOut[0];
      for (const arr of vIn) {
        dst.set(arr, off);
        off += arr.length;
      }
    } else if (node.op === "FULLY_CONNECTED") {
      const [Out, In] = tIn[1].shape;
      const src = vIn[0], wt = vIn[1], bias = vIn[2], dst = vOut[0];
      for (let o = 0; o < Out; o++) {
        let sum = bias ? bias[o] : 0;
        const base = o * In;
        for (let i = 0; i < In; i++) sum += src[i] * wt[base + i];
        dst[o] = applyActivationAndRange(sum, node.opts.act, tOut[0]);
      }
    } else if (node.op === "SOFTMAX") {
      const src = vIn[0], dst = vOut[0], beta = node.opts.beta || 1;
      let max = -Infinity;
      for (let i = 0; i < src.length; i++) if (src[i] > max) max = src[i];
      let sum = 0;
      for (let i = 0; i < src.length; i++) {
        const e = Math.exp((src[i] - max) * beta);
        dst[i] = e;
        sum += e;
      }
      for (let i = 0; i < src.length; i++) dst[i] /= sum;
    } else if (node.op === "MAX_POOL_2D") {
      const [B, H, W, C] = tIn[0].shape;
      const [, Ho, Wo] = tOut[0].shape;
      const sw = node.opts.sw || 2;
      const sh = node.opts.sh || 2;
      const kw = node.opts.kw || 2;
      const kh = node.opts.kh || 2;
      const pad = node.opts.pad || 0;
      const padH = pad === 0 ? Math.max(0, (Ho - 1) * sh + kh - H) : 0;
      const padW = pad === 0 ? Math.max(0, (Wo - 1) * sw + kw - W) : 0;
      const padTop = Math.floor(padH / 2);
      const padLeft = Math.floor(padW / 2);
      const src = vIn[0], dst = vOut[0];
      for (let b = 0; b < B; b++) {
        for (let ho = 0; ho < Ho; ho++) {
          for (let wo = 0; wo < Wo; wo++) {
            const dBase = ((b * Ho + ho) * Wo + wo) * C;
            for (let c = 0; c < C; c++) {
              let mx = -Infinity;
              for (let y = 0; y < kh; y++) {
                const hi = ho * sh + y - padTop;
                if (hi < 0 || hi >= H) continue;
                for (let x = 0; x < kw; x++) {
                  const wi = wo * sw + x - padLeft;
                  if (wi < 0 || wi >= W) continue;
                  const v = src[((b * H + hi) * W + wi) * C + c];
                  if (v > mx) mx = v;
                }
              }
              dst[dBase + c] = applyActivationAndRange(mx === -Infinity ? 0 : mx, node.opts.act, tOut[0]);
            }
          }
        }
      }
    } else if (node.op === "MEAN") {
      const inShape = tIn[0].shape;
      const axes = Array.from(vIn[1] || []).map((a) => (a < 0 ? inShape.length + a : a));
      const src = vIn[0], dst = vOut[0];
      if (inShape.length === 4 && axes.length === 2 && axes[0] === 1 && axes[1] === 2) {
        const [B, H, W, C] = inShape;
        const hw = H * W;
        for (let b = 0; b < B; b++) {
          for (let c = 0; c < C; c++) {
            let sum = 0;
            for (let h = 0; h < H; h++) {
              for (let w = 0; w < W; w++) {
                sum += src[((b * H + h) * W + w) * C + c];
              }
            }
            dst[b * C + c] = sum / hw;
          }
        }
      } else {
        throw new Error(`Unsupported MEAN axes=${JSON.stringify(axes)} for shape=${JSON.stringify(inShape)}`);
      }
    } else if (node.op === "LSTM") {
      
      const x = vIn[0], hPrev = vIn[1], wt = vIn[2], bias = vIn[3], cPrev = vIn[4];
      const H = hPrev.length;
      const In = x.length;
      const stride = In + H;
      const hOut = vOut[0], cOut = vOut[1];
      const gates = new Float32Array(4 * H);
      for (let g = 0; g < 4 * H; g++) {
        let s = bias[g];
        const row = g * stride;
        for (let i = 0; i < In; i++) s += x[i] * wt[row + i];
        for (let j = 0; j < H; j++) s += hPrev[j] * wt[row + In + j];
        gates[g] = s;
      }
      for (let k = 0; k < H; k++) {
        const iG = sigmoid(gates[k]);
        const jG = Math.tanh(gates[H + k]);
        const fG = sigmoid(gates[2 * H + k]);
        const oG = sigmoid(gates[3 * H + k]);
        const c = fG * cPrev[k] + iG * jG;
        cOut[k] = c;
        hOut[k] = oG * Math.tanh(c);
      }
    }
  }
  return vals;
}

module.exports = { runTFLiteModel, SUPPORTED_OPS };
