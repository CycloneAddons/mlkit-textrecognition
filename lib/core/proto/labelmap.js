const fs = require("fs");

function readVarint32(buf, pos, len) {
  let res = 0;
  let shift = 0;
  while (pos < len) {
    const b = buf[pos++];
    res |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [res >>> 0, pos];
    shift += 7;
  }
  throw new Error("Truncated varint in protobuf");
}

function loadLabelMap(filePath) {
  const buf = fs.readFileSync(filePath);
  const len = buf.length;
  const labels = new Map();
  let pos = 0;
  while (pos < len) {
    let topTag;
    [topTag, pos] = readVarint32(buf, pos, len);
    const topWire = topTag & 7;
    if (topWire !== 2) {
      if (topWire === 0) [, pos] = readVarint32(buf, pos, len);
      else if (topWire === 5) pos += 4;
      else if (topWire === 1) pos += 8;
      else break;
      continue;
    }

    let msgLen;
    [msgLen, pos] = readVarint32(buf, pos, len);
    const end = Math.min(len, pos + msgLen);

    let ch = "";
    let id = 0;
    while (pos < end) {
      let tag;
      [tag, pos] = readVarint32(buf, pos, end);
      const wireType = tag & 7;
      if (wireType === 2) {
        let slen;
        [slen, pos] = readVarint32(buf, pos, end);
        ch = buf.toString("utf8", pos, pos + slen);
        pos += slen;
      } else if (wireType === 0) {
        [id, pos] = readVarint32(buf, pos, end);
      } else if (wireType === 5) {
        pos += 4;
      } else if (wireType === 1) {
        pos += 8;
      } else {
        break;
      }
    }
    pos = end;
    if (ch !== "") labels.set(id, ch);
  }
  return labels;
}

module.exports = { loadLabelMap, CTC_BLANK_ID: 436 };
