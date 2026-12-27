const fs = require("fs");

function readVarint(buf, pos) {
  let res = 0n;
  let shift = 0n;
  while (pos < buf.length) {
    const b = buf[pos++];
    res |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [res, pos];
    shift += 7n;
  }
  throw new Error("Truncated varint in protobuf");
}

function loadLabelMap(filePath) {
  const buf = fs.readFileSync(filePath);
  const labels = new Map();
  let pos = 0;
  while (pos < buf.length) {
    const [, p1] = readVarint(buf, pos);
    pos = p1;
    const [lenBig, p2] = readVarint(buf, pos);
    pos = p2;
    const len = Number(lenBig);
    const sub = buf.subarray(pos, pos + len);
    pos += len;

    let sp = 0;
    let ch = "";
    let id = 0;
    while (sp < sub.length) {
      const [tag, np] = readVarint(sub, sp);
      sp = np;
      const wireType = Number(tag & 7n);
      if (wireType === 2) {
        const [slenBig, np2] = readVarint(sub, sp);
        sp = np2;
        const slen = Number(slenBig);
        ch = sub.subarray(sp, sp + slen).toString("utf8");
        sp += slen;
      } else if (wireType === 0) {
        const [val, np2] = readVarint(sub, sp);
        sp = np2;
        id = Number(val);
      }
    }
    if (ch !== "") labels.set(id, ch);
  }
  return labels;
}

module.exports = { loadLabelMap, CTC_BLANK_ID: 436 };
