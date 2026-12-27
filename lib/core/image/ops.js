function resizeGray(src, srcW, srcH, dstW, dstH) {
  const dst = new Uint8Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = src[y0 * srcW + x0];
      const v01 = src[y0 * srcW + x1];
      const v10 = src[y1 * srcW + x0];
      const v11 = src[y1 * srcW + x1];
      const top = v00 + (v01 - v00) * fx;
      const bot = v10 + (v11 - v10) * fx;
      dst[y * dstW + x] = Math.round(top + (bot - top) * fy);
    }
  }
  return dst;
}

function cropGray(src, srcW, srcH, x0, y0, w, h) {
  const xStart = Math.max(0, Math.floor(x0));
  const yStart = Math.max(0, Math.floor(y0));
  const xEnd = Math.min(srcW, Math.ceil(x0 + w));
  const yEnd = Math.min(srcH, Math.ceil(y0 + h));
  const cw = Math.max(1, xEnd - xStart);
  const ch = Math.max(1, yEnd - yStart);
  const out = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      out[y * cw + x] = src[(yStart + y) * srcW + (xStart + x)];
    }
  }
  return { width: cw, height: ch, gray: out };
}

function estimateBackground(gray, w, h) {
  let sum = 0, count = 0;
  for (let x = 0; x < w; x++) {
    sum += gray[x] + gray[(h - 1) * w + x];
    count += 2;
  }
  for (let y = 1; y < h - 1; y++) {
    sum += gray[y * w] + gray[y * w + (w - 1)];
    count += 2;
  }
  return count > 0 ? Math.round(sum / count) : 255;
}

function trimLineMargins(gray, w, h, margin = 3, tol = 18) {
  const bg = estimateBackground(gray, w, h);
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (Math.abs(gray[y * w + x] - bg) > tol) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return { width: w, height: h, gray };
  return cropGray(gray, w, h, minX - margin, minY - margin, maxX - minX + 1 + 2 * margin, maxY - minY + 1 + 2 * margin);
}

function prepareLineWindow(gray, w, h, targetW = 112, targetH = 24) {
  const trimmed = h > targetH ? trimLineMargins(gray, w, h) : { width: w, height: h, gray };
  const cw = trimmed.width;
  const ch = trimmed.height;
  const scaledW = Math.max(1, Math.round((cw * targetH) / ch));
  const resized = resizeGray(trimmed.gray, cw, ch, scaledW, targetH);
  const bg = estimateBackground(resized, scaledW, targetH) / 255;

  if (scaledW <= targetW) {
    const tensor = new Float32Array(targetW * targetH).fill(bg);
    for (let x = 0; x < scaledW; x++) {
      for (let y = 0; y < targetH; y++) {
        tensor[x * targetH + y] = resized[y * scaledW + x] / 255;
      }
    }
    return [tensor];
  }

  
  const windows = [];
  const stride = 80;
  for (let startX = 0; startX < scaledW; startX += stride) {
    const tensor = new Float32Array(targetW * targetH).fill(bg);
    const copyW = Math.min(targetW, scaledW - startX);
    for (let x = 0; x < copyW; x++) {
      for (let y = 0; y < targetH; y++) {
        tensor[x * targetH + y] = resized[y * scaledW + (startX + x)] / 255;
      }
    }
    windows.push(tensor);
    if (startX + targetW >= scaledW) break;
  }
  return windows;
}

module.exports = { resizeGray, cropGray, prepareLineWindow, estimateBackground };
