const fs = require("fs");

const BUILTIN_OPS = {
  0: "ADD",
  1: "AVERAGE_POOL_2D",
  2: "CONCATENATION",
  3: "CONV_2D",
  4: "DEPTHWISE_CONV_2D",
  5: "DEPTH_TO_SPACE",
  6: "DEQUANTIZE",
  9: "FULLY_CONNECTED",
  14: "LOGISTIC",
  16: "LSTM",
  17: "MAX_POOL_2D",
  18: "MUL",
  19: "RELU",
  21: "RELU6",
  22: "RESHAPE",
  25: "SOFTMAX",
  26: "SPACE_TO_DEPTH",
  32: "CUSTOM",
  40: "MEAN",
  49: "SPLIT",
  53: "CAST",
  56: "ARG_MAX",
  65: "SLICE",
  77: "SHAPE",
  82: "REDUCE_MAX",
  83: "PACK",
  88: "UNPACK",
  94: "FILL",
  114: "QUANTIZE",
  128: "CUMSUM",
};

const TENSOR_TYPES = {
  0: "FLOAT32",
  1: "FLOAT16",
  2: "INT32",
  3: "UINT8",
  4: "INT64",
  5: "STRING",
  6: "BOOL",
  7: "INT16",
  9: "INT8",
};

class FlatBufferReader {
  constructor(buf) {
    this.buf = buf;
  }
  u32(o) { return this.buf.readUInt32LE(o); }
  i32(o) { return this.buf.readInt32LE(o); }
  u16(o) { return this.buf.readUInt16LE(o); }
  u8(o) { return this.buf[o]; }
  f32(o) { return this.buf.readFloatLE(o); }
  i64(o) { return this.buf.readBigInt64LE(o); }
  root() { return this.u32(0); }
  vtable(t) { return t - this.i32(t); }
  fieldOffset(t, idx) {
    const vt = this.vtable(t);
    const vlen = this.u16(vt);
    const off = 4 + idx * 2;
    if (off >= vlen) return 0;
    const foff = this.u16(vt + off);
    return foff === 0 ? 0 : t + foff;
  }
  indirect(o) { return o + this.u32(o); }
  str(t, idx) {
    const fo = this.fieldOffset(t, idx);
    if (!fo) return null;
    const so = this.indirect(fo);
    const len = this.u32(so);
    return this.buf.subarray(so + 4, so + 4 + len).toString("utf8");
  }
  vec(t, idx) {
    const fo = this.fieldOffset(t, idx);
    if (!fo) return [];
    const vo = this.indirect(fo);
    const len = this.u32(vo);
    const res = [];
    for (let i = 0; i < len; i++) res.push(vo + 4 + i * 4);
    return res;
  }
  vecI32(t, idx) {
    const fo = this.fieldOffset(t, idx);
    if (!fo) return [];
    const vo = this.indirect(fo);
    const len = this.u32(vo);
    const res = [];
    for (let i = 0; i < len; i++) res.push(this.i32(vo + 4 + i * 4));
    return res;
  }
  vecF32(t, idx) {
    const fo = this.fieldOffset(t, idx);
    if (!fo) return [];
    const vo = this.indirect(fo);
    const len = this.u32(vo);
    const res = [];
    for (let i = 0; i < len; i++) res.push(this.f32(vo + 4 + i * 4));
    return res;
  }
  vecI64(t, idx) {
    const fo = this.fieldOffset(t, idx);
    if (!fo) return [];
    const vo = this.indirect(fo);
    const len = this.u32(vo);
    const res = [];
    for (let i = 0; i < len; i++) res.push(Number(this.i64(vo + 4 + i * 8)));
    return res;
  }
  vecU8(t, idx) {
    const fo = this.fieldOffset(t, idx);
    if (!fo) return null;
    const vo = this.indirect(fo);
    const len = this.u32(vo);
    return this.buf.subarray(vo + 4, vo + 4 + len);
  }
  fU8(t, idx, def = 0) { const fo = this.fieldOffset(t, idx); return fo ? this.u8(fo) : def; }
  fU32(t, idx, def = 0) { const fo = this.fieldOffset(t, idx); return fo ? this.u32(fo) : def; }
  fI32(t, idx, def = 0) { const fo = this.fieldOffset(t, idx); return fo ? this.i32(fo) : def; }
  fF32(t, idx, def = 0) { const fo = this.fieldOffset(t, idx); return fo ? this.f32(fo) : def; }
}

function dequantizeBuffer(raw, shape, typeId, scales, zps, qdim) {
  if (!raw || raw.length === 0) return null;
  const n = shape.reduce((a, b) => a * b, 1);
  if (n === 0 || typeId === 5) return null;
  const f32 = new Float32Array(n);
  if (typeId === 0) {
    for (let i = 0; i < n; i++) f32[i] = raw.readFloatLE(i * 4);
  } else if (typeId === 2) {
    if (scales.length === 1) {
      const sc = scales[0];
      for (let i = 0; i < n; i++) f32[i] = raw.readInt32LE(i * 4) * sc;
    } else {
      for (let i = 0; i < n; i++) f32[i] = raw.readInt32LE(i * 4) * scales[i];
    }
  } else if (typeId === 3) {
    const sc = scales[0], zp = zps[0];
    for (let i = 0; i < n; i++) f32[i] = (raw[i] - zp) * sc;
  } else if (typeId === 9) {
    if (scales.length === 1) {
      const sc = scales[0], zp = zps[0];
      for (let i = 0; i < n; i++) f32[i] = (raw.readInt8(i) - zp) * sc;
    } else {
      const chCount = shape[qdim];
      const inner = shape.slice(qdim + 1).reduce((a, b) => a * b, 1);
      for (let i = 0; i < n; i++) {
        const c = Math.floor(i / inner) % chCount;
        f32[i] = (raw.readInt8(i) - zps[c]) * scales[c];
      }
    }
  }
  return f32;
}

function loadTFLiteModel(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.subarray(4, 8).toString("ascii") !== "TFL3") {
    throw new Error(`Not a TFLite FlatBuffer (missing TFL3 magic): ${filePath}`);
  }
  const fb = new FlatBufferReader(buf);
  const model = fb.root();
  const version = fb.fU32(model, 0, 0);
  const description = fb.str(model, 3) || "";

  const opcodes = fb.vec(model, 1).map((el) => {
    const ot = fb.indirect(el);
    const dep = fb.fU8(ot, 0, 0);
    const custom = fb.str(ot, 1);
    const opVer = fb.fU32(ot, 2, 1);
    const builtin = fb.fieldOffset(ot, 3) ? fb.i32(fb.fieldOffset(ot, 3)) : dep;
    const name = builtin === 32 ? `CUSTOM(${custom})` : (BUILTIN_OPS[builtin] || `OP_${builtin}`);
    return { name, builtin, custom, version: opVer };
  });

  const buffers = fb.vec(model, 4).map((el) => fb.vecU8(fb.indirect(el), 0));
  const sg = fb.indirect(fb.vec(model, 2)[0]);

  const tensors = fb.vec(sg, 0).map((el, idx) => {
    const tt = fb.indirect(el);
    const shape = fb.vecI32(tt, 0);
    const typeId = fb.fU8(tt, 1, 0);
    const bufferIdx = fb.fU32(tt, 2, 0);
    const name = fb.str(tt, 3) || `tensor_${idx}`;
    let scales = [1], zps = [0], qdim = 0;
    const qFo = fb.fieldOffset(tt, 4);
    if (qFo) {
      const qt = fb.indirect(qFo);
      const s = fb.vecF32(qt, 2);
      const z = fb.vecI64(qt, 3);
      if (s.length) scales = s;
      if (z.length) zps = z;
      qdim = fb.fI32(qt, 6, 0);
    }
    const data = dequantizeBuffer(buffers[bufferIdx], shape, typeId, scales, zps, qdim);
    return {
      idx,
      name,
      typeId,
      type: TENSOR_TYPES[typeId] || `TYPE_${typeId}`,
      shape,
      scales,
      zps,
      qdim,
      data,
    };
  });

  const inputs = fb.vecI32(sg, 1);
  const outputs = fb.vecI32(sg, 2);
  const ops = fb.vec(sg, 3).map((el) => {
    const op = fb.indirect(el);
    const oc = opcodes[fb.fU8(op, 0, 0)];
    const opIn = fb.vecI32(op, 1);
    const opOut = fb.vecI32(op, 2);
    const optFo = fb.fieldOffset(op, 4);
    const opt = optFo ? fb.indirect(optFo) : 0;
    const opts = {};
    if (oc.name === "SPACE_TO_DEPTH" && opt) {
      opts.blockSize = fb.fI32(opt, 0);
    } else if (oc.name === "CONV_2D" && opt) {
      opts.pad = fb.fU8(opt, 0);
      opts.sw = fb.fI32(opt, 1, 1);
      opts.sh = fb.fI32(opt, 2, 1);
      opts.act = fb.fU8(opt, 3);
    } else if (oc.name === "DEPTHWISE_CONV_2D" && opt) {
      opts.pad = fb.fU8(opt, 0);
      opts.sw = fb.fI32(opt, 1, 1);
      opts.sh = fb.fI32(opt, 2, 1);
      opts.act = fb.fU8(opt, 4);
    } else if (oc.name === "ADD" && opt) {
      opts.act = fb.fU8(opt, 0);
    } else if (oc.name === "CONCATENATION" && opt) {
      opts.axis = fb.fI32(opt, 0);
      opts.act = fb.fU8(opt, 1);
    } else if (oc.name === "FULLY_CONNECTED" && opt) {
      opts.act = fb.fU8(opt, 0);
    } else if (oc.name === "SOFTMAX" && opt) {
      opts.beta = fb.fF32(opt, 0, 1);
    } else if (oc.name === "MAX_POOL_2D" && opt) {
      opts.pad = fb.fU8(opt, 0);
      opts.sw = fb.fI32(opt, 1, 2);
      opts.sh = fb.fI32(opt, 2, 2);
      opts.kw = fb.fI32(opt, 3, 2);
      opts.kh = fb.fI32(opt, 4, 2);
      opts.act = fb.fU8(opt, 5);
    } else if (oc.name === "MEAN" && opt) {
      opts.keepDims = fb.fU8(opt, 0) !== 0;
    } else if (oc.name === "LSTM" && opt) {
      opts.act = fb.fU8(opt, 0);
      opts.cellClip = fb.fF32(opt, 1);
      opts.projClip = fb.fF32(opt, 2);
      opts.kernelType = fb.fU8(opt, 3);
    }
    return { op: oc.name, custom: oc.custom, inputs: opIn, outputs: opOut, opts };
  });

  return { filePath, version, description, opcodes, tensors, inputs, outputs, ops };
}

module.exports = { loadTFLiteModel, BUILTIN_OPS, TENSOR_TYPES };
