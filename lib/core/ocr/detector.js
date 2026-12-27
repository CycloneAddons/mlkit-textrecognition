const { runTFLiteModel } = require("../tflite/runtime");
const { resizeGray, cropGray, estimateBackground } = require("../image/ops");

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function detectSingleWindow(detectorModel, gray, width, height, scoreThreshold) {
  const inputSize = 256;
  const gridSize = 16;
  const cellStride = inputSize / gridSize; 
  const anchorSize = 32; 

  
  const scale = Math.min(inputSize / width, inputSize / height);
  const scaledW = Math.max(1, Math.round(width * scale));
  const scaledH = Math.max(1, Math.round(height * scale));
  const padX = Math.floor((inputSize - scaledW) / 2);
  const padY = Math.floor((inputSize - scaledH) / 2);

  const resized = resizeGray(gray, width, height, scaledW, scaledH);
  const bg = estimateBackground(gray, width, height);
  const canvas = new Float32Array(inputSize * inputSize).fill((bg - 127) / 127.5);
  for (let y = 0; y < scaledH; y++) {
    for (let x = 0; x < scaledW; x++) {
      canvas[(padY + y) * inputSize + (padX + x)] = (resized[y * scaledW + x] - 127) / 127.5;
    }
  }

  const vals = runTFLiteModel(detectorModel, { [detectorModel.inputs[0]]: canvas });
  const out = vals[detectorModel.outputs[0]]; 

  const activeCells = [];
  for (let gy = 0; gy < gridSize; gy++) {
    for (let gx = 0; gx < gridSize; gx++) {
      const b = (gy * gridSize + gx) * 7;
      const score = sigmoid(out[b]);
      if (score < scoreThreshold) continue;
      const dx = out[b + 1];
      const dy = out[b + 2];
      const dw = out[b + 3];
      const dh = out[b + 4];
      const cx = (gx + 0.5 + dx) * cellStride;
      const cy = (gy + 0.5 + dy) * cellStride;
      const bw = Math.max(cellStride, Math.exp(Math.max(-2, Math.min(2, dw))) * anchorSize);
      const bh = Math.max(cellStride * 0.75, Math.exp(Math.max(-2, Math.min(2, dh))) * anchorSize);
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

  
  activeCells.sort((a, b) => a.gy - b.gy || a.gx - b.gx);
  const lines = [];
  for (const cell of activeCells) {
    let matched = null;
    for (const line of lines) {
      const yOverlap = Math.min(line.y1, cell.y1) - Math.max(line.y0, cell.y0);
      const minH = Math.min(line.y1 - line.y0, cell.y1 - cell.y0);
      const xGap = Math.max(cell.x0 - line.x1, line.x0 - cell.x1);
      if (yOverlap > minH * 0.35 && xGap <= cellStride * 1.5) {
        matched = line;
        break;
      }
    }
    if (matched) {
      matched.x0 = Math.min(matched.x0, cell.x0);
      matched.y0 = Math.min(matched.y0, cell.y0);
      matched.x1 = Math.max(matched.x1, cell.x1);
      matched.y1 = Math.max(matched.y1, cell.y1);
      matched.scores.push(cell.score);
    } else {
      lines.push({
        x0: cell.x0,
        y0: cell.y0,
        x1: cell.x1,
        y1: cell.y1,
        scores: [cell.score],
      });
    }
  }

  
  const padOutX = 3;
  const padOutY = 2;
  return lines
    .map((l) => {
      const ox0 = Math.max(0, Math.floor((l.x0 - padX) / scale) - padOutX);
      const oy0 = Math.max(0, Math.floor((l.y0 - padY) / scale) - padOutY);
      const ox1 = Math.min(width, Math.ceil((l.x1 - padX) / scale) + padOutX);
      const oy1 = Math.min(height, Math.ceil((l.y1 - padY) / scale) + padOutY);
      const avgScore = l.scores.reduce((a, b) => a + b, 0) / l.scores.length;
      return {
        box: { x: ox0, y: oy0, width: Math.max(1, ox1 - ox0), height: Math.max(1, oy1 - oy0) },
        score: Number(avgScore.toFixed(4)),
      };
    })
    .filter((l) => l.box.width >= 4 && l.box.height >= 4)
    .sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
}

function detectTextLines(detectorModel, gray, width, height, options = {}) {
  const scoreThreshold = options.scoreThreshold ?? 0.55; 

  if (width <= 320 && height <= 320) {
    return detectSingleWindow(detectorModel, gray, width, height, scoreThreshold);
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
        const crop = cropGray(gray, width, height, x0, y0, cw, ch);
        const lines = detectSingleWindow(detectorModel, crop.gray, crop.width, crop.height, scoreThreshold);
        for (const l of lines) {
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
