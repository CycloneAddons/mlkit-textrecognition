const rt = require("../tflite/runtime");
const { runTFLiteModel } = rt;
const runModelSingle = typeof rt.runModelSingle === "function" ? rt.runModelSingle : null;

const DET_SIZE = 256;
const DET_GRID = 16;
const DET_STRIDE = DET_SIZE / DET_GRID;
const DET_ANCHOR = 32;
const _detCanvas = new Float32Array(DET_SIZE * DET_SIZE);
const _detLut = new Float32Array(256);
for (let i = 0; i < 256; i++) _detLut[i] = (i - 127) / 127.5;

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function estimateBgRegion(gray, stride, x0, y0, w, h) {
  let sum = 0;
  let count = 0;
  const topOff = y0 * stride + x0;
  const botOff = (y0 + h - 1) * stride + x0;
  for (let x = 0; x < w; x++) {
    sum += gray[topOff + x] + gray[botOff + x];
    count += 2;
  }
  const rightCol = x0 + w - 1;
  for (let y = 1; y < h - 1; y++) {
    const row = (y0 + y) * stride;
    sum += gray[row + x0] + gray[row + rightCol];
    count += 2;
  }
  return count > 0 ? Math.round(sum / count) : 255;
}

/**
 * Fused crop + bilinear resize + normalize directly into reusable 256x256 canvas
 * (eliminates cropGray, resizeGray, and Float32Array allocations on every tile).
 */
function detectSingleWindowRegion(detectorModel, gray, srcStride, x0, y0, width, height, scoreThreshold) {
  const scale = Math.min(DET_SIZE / width, DET_SIZE / height);
  const scaledW = Math.max(1, Math.round(width * scale));
  const scaledH = Math.max(1, Math.round(height * scale));
  const padX = (DET_SIZE - scaledW) >> 1;
  const padY = (DET_SIZE - scaledH) >> 1;

  const bg = estimateBgRegion(gray, srcStride, x0, y0, width, height);
  _detCanvas.fill(_detLut[bg]);

  const scaleX = width / scaledW;
  const scaleY = height / scaledH;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < scaledH; y++) {
    let sy = (y + 0.5) * scaleY - 0.5;
    if (sy < 0) sy = 0;
    else if (sy > maxY) sy = maxY;
    const iy0 = sy | 0;
    const iy1 = iy0 < maxY ? iy0 + 1 : maxY;
    const fy = sy - iy0;
    const r0 = (y0 + iy0) * srcStride + x0;
    const r1 = (y0 + iy1) * srcStride + x0;
    const dstOff = (padY + y) * DET_SIZE + padX;

    if (width === scaledW && height === scaledH) {
      for (let x = 0; x < scaledW; x++) {
        _detCanvas[dstOff + x] = _detLut[gray[r0 + x]];
      }
    } else {
      for (let x = 0; x < scaledW; x++) {
        let sx = (x + 0.5) * scaleX - 0.5;
        if (sx < 0) sx = 0;
        else if (sx > maxX) sx = maxX;
        const ix0 = sx | 0;
        const ix1 = ix0 < maxX ? ix0 + 1 : maxX;
        const fx = sx - ix0;
        const v00 = gray[r0 + ix0];
        const v01 = gray[r0 + ix1];
        const v10 = gray[r1 + ix0];
        const v11 = gray[r1 + ix1];
        const top = v00 + (v01 - v00) * fx;
        const bot = v10 + (v11 - v10) * fx;
        _detCanvas[dstOff + x] = _detLut[(top + (bot - top) * fy + 0.5) | 0];
      }
    }
  }

  let out;
  if (runModelSingle && detectorModel.nativeId != null) {
    out = runModelSingle(detectorModel.nativeId, _detCanvas);
  } else {
    const vals = runTFLiteModel(detectorModel, { [detectorModel.inputs[0]]: _detCanvas });
    out = vals[detectorModel.outputs[0]];
  }

  const activeCells = [];
  for (let gy = 0; gy < DET_GRID; gy++) {
    for (let gx = 0; gx < DET_GRID; gx++) {
      const b = (gy * DET_GRID + gx) * 7;
      const score = sigmoid(out[b]);
      if (score < scoreThreshold) continue;
      const dx = out[b + 1];
      const dy = out[b + 2];
      const dw = out[b + 3];
      const dh = out[b + 4];
      const cx = (gx + 0.5 + dx) * DET_STRIDE;
      const cy = (gy + 0.5 + dy) * DET_STRIDE;
      const bw = Math.max(DET_STRIDE, Math.exp(Math.max(-2, Math.min(2, dw))) * DET_ANCHOR);
      const bh = Math.max(DET_STRIDE * 0.75, Math.exp(Math.max(-2, Math.min(2, dh))) * DET_ANCHOR);
      activeCells.push({
        gy,
        gx,
        score,
        x0: cx - bw / 2,
        y0: cy - bh / 2,
        x1: cx + bw / 2,
        y1: cy + bh / 2,
      });
    }
  }

  if (activeCells.length === 0) return [];
  activeCells.sort((a, b) => a.gy - b.gy || a.gx - b.gx);
  const lines = [];
  for (let i = 0; i < activeCells.length; i++) {
    const cell = activeCells[i];
    let matched = null;
    for (let j = 0; j < lines.length; j++) {
      const line = lines[j];
      const yOverlap = Math.min(line.y1, cell.y1) - Math.max(line.y0, cell.y0);
      const minH = Math.min(line.y1 - line.y0, cell.y1 - cell.y0);
      const xGap = Math.max(cell.x0 - line.x1, line.x0 - cell.x1);
      if (yOverlap > minH * 0.35 && xGap <= DET_STRIDE * 1.5) {
        matched = line;
        break;
      }
    }
    if (matched) {
      if (cell.x0 < matched.x0) matched.x0 = cell.x0;
      if (cell.y0 < matched.y0) matched.y0 = cell.y0;
      if (cell.x1 > matched.x1) matched.x1 = cell.x1;
      if (cell.y1 > matched.y1) matched.y1 = cell.y1;
      matched.scoreSum += cell.score;
      matched.scoreCnt++;
    } else {
      lines.push({
        x0: cell.x0,
        y0: cell.y0,
        x1: cell.x1,
        y1: cell.y1,
        scoreSum: cell.score,
        scoreCnt: 1,
      });
    }
  }

  const padOutX = 3;
  const padOutY = 2;
  const results = [];
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    const ox0 = Math.max(0, Math.floor((l.x0 - padX) / scale) - padOutX);
    const oy0 = Math.max(0, Math.floor((l.y0 - padY) / scale) - padOutY);
    const ox1 = Math.min(width, Math.ceil((l.x1 - padX) / scale) + padOutX);
    const oy1 = Math.min(height, Math.ceil((l.y1 - padY) / scale) + padOutY);
    const bw = Math.max(1, ox1 - ox0);
    const bh = Math.max(1, oy1 - oy0);
    if (bw >= 4 && bh >= 4) {
      results.push({
        box: { x: ox0, y: oy0, width: bw, height: bh },
        score: Number((l.scoreSum / l.scoreCnt).toFixed(4)),
      });
    }
  }
  return results.sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
}

function detectTextLines(detectorModel, gray, width, height, options = {}) {
  const scoreThreshold = options.scoreThreshold ?? 0.55; 

  if (width <= 320 && height <= 320) {
    return detectSingleWindowRegion(detectorModel, gray, width, 0, 0, width, height, scoreThreshold);
  }

  const allBoxes = [];
  for (const tileScale of [1, 2]) {
    const win = 256 * tileScale;
    const step = 192 * tileScale;
    for (let y0 = 0; y0 < height; y0 += step) {
      for (let x0 = 0; x0 < width; x0 += step) {
        const cw = Math.min(win, width - x0);
        const ch = Math.min(win, height - y0);
        if (cw < 32 || ch < 16) continue;
        // Skip completely flat/solid tiles (zero text possible) using O(1) strided sample
        let minV = 255, maxV = 0;
        const stepS = tileScale === 1 ? 8 : 16;
        for (let sy = y0; sy < y0 + ch; sy += stepS) {
          const row = sy * width;
          for (let sx = x0; sx < x0 + cw; sx += stepS) {
            const v = gray[row + sx];
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
          }
          if (maxV - minV >= 18) break;
        }
        if (maxV - minV < 18) {
          if (x0 + win >= width) break;
          continue;
        }
        const lines = detectSingleWindowRegion(detectorModel, gray, width, x0, y0, cw, ch, scoreThreshold);
        for (let i = 0; i < lines.length; i++) {
          const l = lines[i];
          allBoxes.push({
            box: { x: x0 + l.box.x, y: y0 + l.box.y, width: l.box.width, height: l.box.height },
            score: l.score,
          });
        }
        if (x0 + win >= width) break;
      }
      if (y0 + win >= height) break;
    }
  }

  
  allBoxes.sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
  const merged = [];
  for (const item of allBoxes) {
    const b = item.box;
    let found = null;
    for (const m of merged) {
      const mb = m.box;
      const yOv = Math.min(mb.y + mb.height, b.y + b.height) - Math.max(mb.y, b.y);
      const minH = Math.min(mb.height, b.height);
      const xGap = Math.max(b.x - (mb.x + mb.width), mb.x - (b.x + b.width));
      if (yOv > minH * 0.45 && xGap <= 12) {
        found = m;
        break;
      }
    }
    if (found) {
      const mb = found.box;
      const nx = Math.min(mb.x, b.x);
      const ny = Math.min(mb.y, b.y);
      const nx1 = Math.max(mb.x + mb.width, b.x + b.width);
      const ny1 = Math.max(mb.y + mb.height, b.y + b.height);
      found.box = { x: nx, y: ny, width: nx1 - nx, height: ny1 - ny };
      found.score = Number(Math.max(found.score, item.score).toFixed(4));
    } else {
      merged.push({ box: { ...b }, score: item.score });
    }
  }

  return merged.sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
}

module.exports = { detectTextLines };
