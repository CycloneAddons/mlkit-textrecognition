function resizeGray(src, srcW, srcH, dstW, dstH) {
  const dst = new Uint8Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  const maxX = srcW - 1;
  const maxY = srcH - 1;
  for (let y = 0; y < dstH; y++) {
    let sy = (y + 0.5) * scaleY - 0.5;
    if (sy < 0) sy = 0;
    else if (sy > maxY) sy = maxY;
    const y0 = sy | 0;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const dRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      let sx = (x + 0.5) * scaleX - 0.5;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      const x0 = sx | 0;
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const fx = sx - x0;
      const v00 = src[row0 + x0];
      const v01 = src[row0 + x1];
      const v10 = src[row1 + x0];
      const v11 = src[row1 + x1];
      const top = v00 + (v01 - v00) * fx;
      const bot = v10 + (v11 - v10) * fx;
      dst[dRow + x] = (top + (bot - top) * fy + 0.5) | 0;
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
    const srcOff = (yStart + y) * srcW + xStart;
    out.set(src.subarray(srcOff, srcOff + cw), y * cw);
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
