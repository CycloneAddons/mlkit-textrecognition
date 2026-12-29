const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");
const zlib = require("zlib");

const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
  CRC32_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC32_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePNG(buf) {
  if (!buf.subarray(0, 8).equals(PNG_SIG)) {
    throw new Error("Invalid PNG signature");
  }
  let pos = 8;
  let width = 0, height = 0, bitDepth = 0, colorType = 0;
  let palette = null;
  const idatChunks = [];

  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.subarray(pos + 4, pos + 8).toString("ascii");
    const data = buf.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
      if (bitDepth !== 8) throw new Error(`Unsupported PNG bit depth: ${bitDepth} (expected 8)`);
      if (data[12] !== 0) throw new Error("Interlaced PNG is not supported");
    } else if (type === "PLTE") {
      palette = data;
    } else if (type === "IDAT") {
      idatChunks.push(data);
    } else if (type === "IEND") {
      break;
    }
  }

  const bppMap = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
  const bpp = bppMap[colorType];
  if (!bpp) throw new Error(`Unsupported PNG colorType: ${colorType}`);

  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const recon = Buffer.alloc(height * stride);

  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const rowIn = y * (stride + 1) + 1;
    const rowOut = y * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[rowIn + x];
      const a = x >= bpp ? recon[rowOut + x - bpp] : 0;
      const b = y > 0 ? recon[rowOut - stride + x] : 0;
      const c = x >= bpp && y > 0 ? recon[rowOut - stride + x - bpp] : 0;
      let out = val;
      if (filter === 1) out = (val + a) & 0xff;
      else if (filter === 2) out = (val + b) & 0xff;
      else if (filter === 3) out = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) out = (val + paethPredictor(a, b, c)) & 0xff;
      else if (filter !== 0) throw new Error(`Unsupported PNG filter: ${filter}`);
      recon[rowOut + x] = out;
    }
  }

  const total = width * height;
  const gray = new Uint8Array(total);
  const maxRgb = new Uint8Array(total);
  if (colorType === 0) {
    gray.set(recon.subarray(0, total));
    maxRgb.set(gray);
  } else if (colorType === 2) {
    for (let i = 0, o = 0; i < total; i++, o += 3) {
      const r = recon[o], g = recon[o + 1], b = recon[o + 2];
      gray[i] = (77 * r + 150 * g + 29 * b + 128) >> 8;
      let mx = r > g ? r : g;
      maxRgb[i] = mx > b ? mx : b;
    }
  } else if (colorType === 3) {
    for (let i = 0; i < total; i++) {
      const idx = recon[i] * 3;
      const r = palette[idx], g = palette[idx + 1], b = palette[idx + 2];
      gray[i] = (77 * r + 150 * g + 29 * b + 128) >> 8;
      let mx = r > g ? r : g;
      maxRgb[i] = mx > b ? mx : b;
    }
  } else if (colorType === 4) {
    for (let i = 0, o = 0; i < total; i++, o += 2) {
      gray[i] = maxRgb[i] = recon[o];
    }
  } else if (colorType === 6) {
    for (let i = 0, o = 0; i < total; i++, o += 4) {
      const a = recon[o + 3];
      const r = recon[o], g = recon[o + 1], b = recon[o + 2];
      const lum = (77 * r + 150 * g + 29 * b + 128) >> 8;
      let mx = r > g ? r : g;
      if (b > mx) mx = b;
      if (a === 255) {
        gray[i] = lum;
        maxRgb[i] = mx;
      } else {
        const inv = 255 - a;
        gray[i] = (lum * a + 255 * inv + 127) / 255 | 0;
        maxRgb[i] = (mx * a + 255 * inv + 127) / 255 | 0;
      }
    }
  }
  return { width, height, gray, maxRgb };
}

function encodeGrayPNG(width, height, gray) {
  const rowStride = width + 1;
  const raw = Buffer.allocUnsafe(height * rowStride);
  for (let y = 0; y < height; y++) {
    const dst = y * rowStride;
    raw[dst] = 0;
    const src = y * width;
    raw.set(gray.subarray(src, src + width), dst + 1);
  }
  const idat = zlib.deflateSync(raw);

  function chunk(type, data) {
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, 4, "ascii");
    data.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
    return out;
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; 
  ihdr[9] = 0; 
  return Buffer.concat([PNG_SIG, chunk("IHDR", ihdr), chunk("IDAT", idat), chunk("IEND", Buffer.alloc(0))]);
}

function decodePNM(buf) {
  let pos = 0;
  function nextToken() {
    while (pos < buf.length) {
      const ch = buf[pos];
      if (ch === 0x23) { while (pos < buf.length && buf[pos] !== 0x0a) pos++; }
      else if (ch <= 0x20) pos++;
      else break;
    }
    const start = pos;
    while (pos < buf.length && buf[pos] > 0x20) pos++;
    return buf.subarray(start, pos).toString("ascii");
  }
  const magic = nextToken();
  const width = Number(nextToken());
  const height = Number(nextToken());
  const maxVal = Number(nextToken());
  pos++; 
  const gray = new Uint8Array(width * height);
  if (magic === "P5") {
    for (let i = 0; i < gray.length; i++) gray[i] = Math.round((buf[pos + i] * 255) / maxVal);
  } else if (magic === "P6") {
    for (let i = 0; i < gray.length; i++) {
      const o = pos + i * 3;
      gray[i] = Math.round((0.299 * buf[o] + 0.587 * buf[o + 1] + 0.114 * buf[o + 2]) * 255 / maxVal);
    }
  } else {
    throw new Error(`Unsupported PNM magic: ${magic}`);
  }
  return { width, height, gray };
}

function decodeViaSystemDrawing(filePath) {
  const tmpPng = path.join(os.tmpdir(), `mlkit_dec_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}.png`);
  try {
    const psScript = `Add-Type -AssemblyName System.Drawing; $b=[System.Drawing.Bitmap]::FromFile($env:MLKIT_SRC); $b.Save($env:MLKIT_DST,[System.Drawing.Imaging.ImageFormat]::Png); $b.Dispose()`;
    execFileSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", psScript], {
      env: { ...process.env, MLKIT_SRC: filePath, MLKIT_DST: tmpPng },
      stdio: "ignore",
    });
    return decodePNG(fs.readFileSync(tmpPng));
  } finally {
    if (fs.existsSync(tmpPng)) fs.unlinkSync(tmpPng);
  }
}

function loadImageChannels(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.subarray(0, 8).equals(PNG_SIG)) return decodePNG(buf);
  const head = buf.subarray(0, 2).toString("ascii");
  if (head === "P5" || head === "P6") {
    const pnm = decodePNM(buf);
    return { ...pnm, maxRgb: pnm.gray };
  }
  const ext = path.extname(filePath).toLowerCase();
  if (ext === ".jpg" || ext === ".jpeg" || ext === ".bmp" || (buf[0] === 0xff && buf[1] === 0xd8)) {
    return decodeViaSystemDrawing(filePath);
  }
  throw new Error(`Unsupported image format for ${filePath}. Supported: PNG, JPEG, BMP, PGM/PPM (P5/P6).`);
}

function loadGrayscaleImage(filePath) {
  const { width, height, gray } = loadImageChannels(filePath);
  return { width, height, gray };
}

module.exports = { loadGrayscaleImage, loadImageChannels, decodePNG, encodeGrayPNG };
