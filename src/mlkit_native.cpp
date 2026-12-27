#include <node_api.h>
#ifdef _WIN32
#include <windows.h>
#include <gdiplus.h>
#else
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// Minimal FlatBuffer reader for TFL3 schema
struct FB {
  const uint8_t* buf;
  size_t len;

  uint32_t u32(size_t o) const {
    uint32_t v = 0;
    if (o + 4 <= len) std::memcpy(&v, buf + o, 4);
    return v;
  }
  int32_t i32(size_t o) const {
    int32_t v = 0;
    if (o + 4 <= len) std::memcpy(&v, buf + o, 4);
    return v;
  }
  uint16_t u16(size_t o) const {
    uint16_t v = 0;
    if (o + 2 <= len) std::memcpy(&v, buf + o, 2);
    return v;
  }
  uint8_t u8(size_t o) const { return o < len ? buf[o] : 0; }
  float f32(size_t o) const {
    float v = 0;
    if (o + 4 <= len) std::memcpy(&v, buf + o, 4);
    return v;
  }
  int64_t i64(size_t o) const {
    int64_t v = 0;
    if (o + 8 <= len) std::memcpy(&v, buf + o, 8);
    return v;
  }
  size_t root() const { return u32(0); }
  size_t vtable(size_t t) const { return t - i32(t); }
  size_t fieldOffset(size_t t, int idx) const {
    size_t vt = vtable(t);
    uint16_t vlen = u16(vt);
    size_t off = 4 + idx * 2;
    if (off >= vlen) return 0;
    uint16_t foff = u16(vt + off);
    return foff == 0 ? 0 : t + foff;
  }
  size_t indirect(size_t o) const { return o + u32(o); }
  std::string str(size_t t, int idx) const {
    size_t fo = fieldOffset(t, idx);
    if (!fo) return "";
    size_t so = indirect(fo);
    uint32_t slen = u32(so);
    if (so + 4 + slen > len) return "";
    return std::string(reinterpret_cast<const char*>(buf + so + 4), slen);
  }
  std::vector<size_t> vec(size_t t, int idx) const {
    std::vector<size_t> res;
    size_t fo = fieldOffset(t, idx);
    if (!fo) return res;
    size_t vo = indirect(fo);
    uint32_t vlen = u32(vo);
    res.reserve(vlen);
    for (uint32_t i = 0; i < vlen; i++) res.push_back(vo + 4 + i * 4);
    return res;
  }
  std::vector<int32_t> vecI32(size_t t, int idx) const {
    std::vector<int32_t> res;
    size_t fo = fieldOffset(t, idx);
    if (!fo) return res;
    size_t vo = indirect(fo);
    uint32_t vlen = u32(vo);
    res.reserve(vlen);
    for (uint32_t i = 0; i < vlen; i++) res.push_back(i32(vo + 4 + i * 4));
    return res;
  }
  std::vector<float> vecF32(size_t t, int idx) const {
    std::vector<float> res;
    size_t fo = fieldOffset(t, idx);
    if (!fo) return res;
    size_t vo = indirect(fo);
    uint32_t vlen = u32(vo);
    res.reserve(vlen);
    for (uint32_t i = 0; i < vlen; i++) res.push_back(f32(vo + 4 + i * 4));
    return res;
  }
  std::vector<int64_t> vecI64(size_t t, int idx) const {
    std::vector<int64_t> res;
    size_t fo = fieldOffset(t, idx);
    if (!fo) return res;
    size_t vo = indirect(fo);
    uint32_t vlen = u32(vo);
    res.reserve(vlen);
    for (uint32_t i = 0; i < vlen; i++) res.push_back(i64(vo + 4 + i * 8));
    return res;
  }
  std::pair<const uint8_t*, size_t> vecU8(size_t t, int idx) const {
    size_t fo = fieldOffset(t, idx);
    if (!fo) return {nullptr, 0};
    size_t vo = indirect(fo);
    uint32_t vlen = u32(vo);
    return {buf + vo + 4, vlen};
  }
  uint8_t fU8(size_t t, int idx, uint8_t def = 0) const { size_t fo = fieldOffset(t, idx); return fo ? u8(fo) : def; }
  uint32_t fU32(size_t t, int idx, uint32_t def = 0) const { size_t fo = fieldOffset(t, idx); return fo ? u32(fo) : def; }
  int32_t fI32(size_t t, int idx, int32_t def = 0) const { size_t fo = fieldOffset(t, idx); return fo ? i32(fo) : def; }
  float fF32(size_t t, int idx, float def = 0.0f) const { size_t fo = fieldOffset(t, idx); return fo ? f32(fo) : def; }
};

struct Tensor {
  std::string name;
  uint8_t typeId = 0;
  std::vector<int32_t> shape;
  std::vector<float> scales;
  std::vector<int64_t> zps;
  int32_t qdim = 0;
  bool hasConstData = false;
  std::vector<float> constData;
  size_t numElements() const {
    size_t n = 1;
    for (int32_t d : shape) n *= static_cast<size_t>(std::max(0, d));
    return n;
  }
};

struct OpNode {
  int32_t builtin = 0;
  std::string opName;
  std::string customName;
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
  uint8_t pad = 0;
  int32_t sw = 1, sh = 1, kw = 2, kh = 2;
  uint8_t act = 0;
  int32_t blockSize = 1;
  int32_t axis = 0;
  float beta = 1.0f;
  float cellClip = 0.0f, projClip = 0.0f;
  uint8_t kernelType = 0;
  bool keepDims = false;
};

struct TFLiteModel {
  std::string path;
  std::vector<Tensor> tensors;
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
  std::vector<OpNode> ops;
  std::vector<std::vector<float>> workspace;
  std::vector<float> acc;
  std::vector<float> im2col;
};

std::string builtinName(int32_t code, const std::string& custom) {
  if (code == 32) return "CUSTOM(" + custom + ")";
  switch (code) {
    case 0: return "ADD";
    case 1: return "AVERAGE_POOL_2D";
    case 2: return "CONCATENATION";
    case 3: return "CONV_2D";
    case 4: return "DEPTHWISE_CONV_2D";
    case 5: return "DEPTH_TO_SPACE";
    case 6: return "DEQUANTIZE";
    case 9: return "FULLY_CONNECTED";
    case 14: return "LOGISTIC";
    case 16: return "LSTM";
    case 17: return "MAX_POOL_2D";
    case 18: return "MUL";
    case 19: return "RELU";
    case 21: return "RELU6";
    case 22: return "RESHAPE";
    case 23: return "RESIZE_BILINEAR";
    case 25: return "SOFTMAX";
    case 26: return "SPACE_TO_DEPTH";
    case 34: return "PAD";
    case 36: return "GATHER";
    case 39: return "TRANSPOSE";
    case 40: return "MEAN";
    case 41: return "SUB";
    case 42: return "DIV";
    case 45: return "STRIDED_SLICE";
    case 47: return "EXP";
    case 49: return "SPLIT";
    case 53: return "CAST";
    case 54: return "PRELU";
    case 55: return "MAXIMUM";
    case 56: return "ARG_MAX";
    case 57: return "MINIMUM";
    case 65: return "SLICE";
    case 77: return "SHAPE";
    case 82: return "REDUCE_MAX";
    case 83: return "PACK";
    case 88: return "UNPACK";
    case 94: return "FILL";
    case 97: return "RESIZE_NEAREST_NEIGHBOR";
    case 114: return "QUANTIZE";
    case 117: return "HARD_SWISH";
    case 128: return "CUMSUM";
    default: return "OP_" + std::to_string(code);
  }
}

inline float applyAct(float v, uint8_t act, const Tensor& outT) {
  if (act == 1) v = v < 0.0f ? 0.0f : v;
  else if (act == 3) v = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
  if (outT.typeId == 3 && !outT.zps.empty() && outT.zps[0] == 0 &&
      !outT.scales.empty() && std::abs(outT.scales[0] * 255.0f - 6.0f) < 0.05f) {
    if (v < 0.0f) v = 0.0f;
    else if (v > 6.0f) v = 6.0f;
  }
  return v;
}

std::unique_ptr<TFLiteModel> parseModelFile(const std::string& filePath) {
  std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Cannot open model: " + filePath);
  size_t fsize = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<uint8_t> raw(fsize);
  ifs.read(reinterpret_cast<char*>(raw.data()), fsize);
  if (fsize < 8 || std::memcmp(raw.data() + 4, "TFL3", 4) != 0) {
    throw std::runtime_error("Not a TFL3 FlatBuffer: " + filePath);
  }

  FB fb{raw.data(), raw.size()};
  size_t model = fb.root();

  struct Opcode { int32_t builtin; std::string custom; std::string name; };
  std::vector<Opcode> opcodes;
  for (size_t el : fb.vec(model, 1)) {
    size_t ot = fb.indirect(el);
    uint8_t dep = fb.fU8(ot, 0, 0);
    std::string cust = fb.str(ot, 1);
    int32_t b = fb.fieldOffset(ot, 3) ? fb.i32(fb.fieldOffset(ot, 3)) : dep;
    opcodes.push_back({b, cust, builtinName(b, cust)});
  }

  std::vector<std::pair<const uint8_t*, size_t>> buffers;
  for (size_t el : fb.vec(model, 4)) {
    buffers.push_back(fb.vecU8(fb.indirect(el), 0));
  }

  auto sgVec = fb.vec(model, 2);
  size_t sg = fb.indirect(sgVec[0]);

  auto m = std::make_unique<TFLiteModel>();
  m->path = filePath;

  auto tVec = fb.vec(sg, 0);
  m->tensors.resize(tVec.size());
  for (size_t idx = 0; idx < tVec.size(); idx++) {
    size_t tt = fb.indirect(tVec[idx]);
    Tensor& t = m->tensors[idx];
    t.shape = fb.vecI32(tt, 0);
    t.typeId = fb.fU8(tt, 1, 0);
    uint32_t bufIdx = fb.fU32(tt, 2, 0);
    t.name = fb.str(tt, 3);
    if (t.name.empty()) t.name = "tensor_" + std::to_string(idx);
    t.scales = {1.0f};
    t.zps = {0};
    size_t qFo = fb.fieldOffset(tt, 4);
    if (qFo) {
      size_t qt = fb.indirect(qFo);
      auto s = fb.vecF32(qt, 2);
      auto z = fb.vecI64(qt, 3);
      if (!s.empty()) t.scales = std::move(s);
      if (!z.empty()) t.zps = std::move(z);
      t.qdim = fb.fI32(qt, 6, 0);
    }

    auto bpair = bufIdx < buffers.size() ? buffers[bufIdx] : std::pair<const uint8_t*, size_t>{nullptr, 0};
    size_t n = t.numElements();
    if (bpair.first && bpair.second > 0 && n > 0 && t.typeId != 5) {
      t.hasConstData = true;
      t.constData.resize(n);
      if (t.typeId == 0 && bpair.second >= n * 4) {
        std::memcpy(t.constData.data(), bpair.first, n * 4);
      } else if (t.typeId == 2 && bpair.second >= n * 4) {
        for (size_t i = 0; i < n; i++) {
          int32_t iv = 0;
          std::memcpy(&iv, bpair.first + i * 4, 4);
          float sc = t.scales.size() == 1 ? t.scales[0] : t.scales[i];
          t.constData[i] = iv * sc;
        }
      } else if (t.typeId == 3 && bpair.second >= n) {
        float sc = t.scales[0];
        int64_t zp = t.zps[0];
        for (size_t i = 0; i < n; i++) t.constData[i] = (bpair.first[i] - zp) * sc;
      } else if (t.typeId == 9 && bpair.second >= n) {
        if (t.scales.size() == 1) {
          float sc = t.scales[0];
          int64_t zp = t.zps[0];
          for (size_t i = 0; i < n; i++) {
            t.constData[i] = (static_cast<int8_t>(bpair.first[i]) - zp) * sc;
          }
        } else {
          int32_t chCount = t.shape[t.qdim];
          size_t inner = 1;
          for (size_t d = t.qdim + 1; d < t.shape.size(); d++) inner *= t.shape[d];
          for (size_t i = 0; i < n; i++) {
            size_t c = (i / inner) % chCount;
            t.constData[i] = (static_cast<int8_t>(bpair.first[i]) - t.zps[c]) * t.scales[c];
          }
        }
      }
    }
  }

  m->inputs = fb.vecI32(sg, 1);
  m->outputs = fb.vecI32(sg, 2);

  for (size_t el : fb.vec(sg, 3)) {
    size_t op = fb.indirect(el);
    uint8_t ocIdx = fb.fU8(op, 0, 0);
    const auto& oc = opcodes[ocIdx];
    OpNode node;
    node.builtin = oc.builtin;
    node.opName = oc.name;
    node.customName = oc.custom;
    node.inputs = fb.vecI32(op, 1);
    node.outputs = fb.vecI32(op, 2);
    size_t optFo = fb.fieldOffset(op, 4);
    size_t opt = optFo ? fb.indirect(optFo) : 0;
    if (opt) {
      if (oc.name == "SPACE_TO_DEPTH" || oc.name == "DEPTH_TO_SPACE") {
        node.blockSize = fb.fI32(opt, 0, 1);
      } else if (oc.name == "CONV_2D") {
        node.pad = fb.fU8(opt, 0);
        node.sw = fb.fI32(opt, 1, 1);
        node.sh = fb.fI32(opt, 2, 1);
        node.act = fb.fU8(opt, 3);
      } else if (oc.name == "DEPTHWISE_CONV_2D") {
        node.pad = fb.fU8(opt, 0);
        node.sw = fb.fI32(opt, 1, 1);
        node.sh = fb.fI32(opt, 2, 1);
        node.act = fb.fU8(opt, 4);
      } else if (oc.name == "MAX_POOL_2D" || oc.name == "AVERAGE_POOL_2D") {
        node.pad = fb.fU8(opt, 0);
        node.sw = fb.fI32(opt, 1, 2);
        node.sh = fb.fI32(opt, 2, 2);
        node.kw = fb.fI32(opt, 3, 2);
        node.kh = fb.fI32(opt, 4, 2);
        node.act = fb.fU8(opt, 5);
      } else if (oc.name == "ADD" || oc.name == "MUL" || oc.name == "FULLY_CONNECTED") {
        node.act = fb.fU8(opt, 0);
      } else if (oc.name == "CONCATENATION") {
        node.axis = fb.fI32(opt, 0);
        node.act = fb.fU8(opt, 1);
      } else if (oc.name == "SOFTMAX") {
        node.beta = fb.fF32(opt, 0, 1.0f);
      } else if (oc.name == "LSTM") {
        node.act = fb.fU8(opt, 0);
        node.cellClip = fb.fF32(opt, 1);
        node.projClip = fb.fF32(opt, 2);
        node.kernelType = fb.fU8(opt, 3);
      } else if (oc.name == "MEAN") {
        node.keepDims = fb.fU8(opt, 0) != 0;
      }
    }
    m->ops.push_back(std::move(node));
  }

  m->workspace.resize(m->tensors.size());
  for (size_t i = 0; i < m->tensors.size(); i++) {
    if (m->tensors[i].hasConstData) m->workspace[i] = m->tensors[i].constData;
    else m->workspace[i].resize(m->tensors[i].numElements(), 0.0f);
  }
  return m;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static inline float hsum256(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
void convDot4Avx2(const float* patch, const float* wt, const float* bias, float* dst, int K, int Cout, uint8_t act, const Tensor& outT) {
  int co = 0;
  for (; co + 3 < Cout; co += 4) {
    const float* w0 = wt + (co + 0) * K;
    const float* w1 = wt + (co + 1) * K;
    const float* w2 = wt + (co + 2) * K;
    const float* w3 = wt + (co + 3) * K;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < K; k += 8) {
      __m256 pv = _mm256_loadu_ps(patch + k);
      s0 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(w0 + k), s0);
      s1 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(w1 + k), s1);
      s2 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(w2 + k), s2);
      s3 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(w3 + k), s3);
    }
    float r0 = (bias ? bias[co + 0] : 0.0f) + hsum256(s0);
    float r1 = (bias ? bias[co + 1] : 0.0f) + hsum256(s1);
    float r2 = (bias ? bias[co + 2] : 0.0f) + hsum256(s2);
    float r3 = (bias ? bias[co + 3] : 0.0f) + hsum256(s3);
    for (; k < K; k++) {
      float p = patch[k];
      r0 += p * w0[k];
      r1 += p * w1[k];
      r2 += p * w2[k];
      r3 += p * w3[k];
    }
    dst[co + 0] = applyAct(r0, act, outT);
    dst[co + 1] = applyAct(r1, act, outT);
    dst[co + 2] = applyAct(r2, act, outT);
    dst[co + 3] = applyAct(r3, act, outT);
  }
  for (; co < Cout; co++) {
    const float* w = wt + co * K;
    float r = bias ? bias[co] : 0.0f;
    for (int k = 0; k < K; k++) r += patch[k] * w[k];
    dst[co] = applyAct(r, act, outT);
  }
}
#endif

void convDotScalar(const float* patch, const float* wt, const float* bias, float* dst, int K, int Cout, uint8_t act, const Tensor& outT) {
  for (int co = 0; co < Cout; co++) {
    const float* w = wt + co * K;
    float r = bias ? bias[co] : 0.0f;
    for (int k = 0; k < K; k++) r += patch[k] * w[k];
    dst[co] = applyAct(r, act, outT);
  }
}

void executeModel(TFLiteModel& m) {
  std::vector<float>& acc = m.acc;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  static const bool hasAvx2Fma = false;
#endif
  for (const auto& node : m.ops) {
    const Tensor* tIn0 = (!node.inputs.empty() && node.inputs[0] >= 0) ? &m.tensors[node.inputs[0]] : nullptr;
    const Tensor* tIn1 = (node.inputs.size() > 1 && node.inputs[1] >= 0) ? &m.tensors[node.inputs[1]] : nullptr;
    const Tensor& tOut0 = m.tensors[node.outputs[0]];

    const float* vIn0 = (!node.inputs.empty() && node.inputs[0] >= 0) ? m.workspace[node.inputs[0]].data() : nullptr;
    const float* vIn1 = (node.inputs.size() > 1 && node.inputs[1] >= 0) ? m.workspace[node.inputs[1]].data() : nullptr;
    const float* vIn2 = (node.inputs.size() > 2 && node.inputs[2] >= 0) ? m.workspace[node.inputs[2]].data() : nullptr;
    float* vOut0 = m.workspace[node.outputs[0]].data();
    size_t outN = m.workspace[node.outputs[0]].size();

    const std::string& op = node.opName;
    if (op == "QUANTIZE" || op == "DEQUANTIZE" || op == "RESHAPE" || op == "CAST") {
      std::memcpy(vOut0, vIn0, std::min(outN, m.workspace[node.inputs[0]].size()) * sizeof(float));
    } else if (op == "RELU") {
      for (size_t i = 0; i < outN; i++) vOut0[i] = vIn0[i] > 0.0f ? vIn0[i] : 0.0f;
    } else if (op == "RELU6") {
      for (size_t i = 0; i < outN; i++) vOut0[i] = std::min(6.0f, std::max(0.0f, vIn0[i]));
    } else if (op == "LOGISTIC") {
      for (size_t i = 0; i < outN; i++) vOut0[i] = 1.0f / (1.0f + std::exp(-vIn0[i]));
    } else if (op == "HARD_SWISH") {
      for (size_t i = 0; i < outN; i++) {
        float x = vIn0[i];
        vOut0[i] = x * std::min(6.0f, std::max(0.0f, x + 3.0f)) / 6.0f;
      }
    } else if (op == "EXP") {
      for (size_t i = 0; i < outN; i++) vOut0[i] = std::exp(vIn0[i]);
    } else if (op == "SPACE_TO_DEPTH") {
      int B = tIn0->shape[0], H = tIn0->shape[1], W = tIn0->shape[2], C = tIn0->shape[3];
      int bs = node.blockSize, Ho = H / bs, Wo = W / bs, Co = C * bs * bs;
      for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
          int ho = h / bs, bh = h % bs;
          for (int w = 0; w < W; w++) {
            int wo = w / bs, bw = w % bs;
            const float* src = vIn0 + ((b * H + h) * W + w) * C;
            float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * Co + (bh * bs + bw) * C;
            std::memcpy(dst, src, C * sizeof(float));
          }
        }
      }
    } else if (op == "CONV_2D") {
      int B = tIn0->shape[0], H = tIn0->shape[1], W = tIn0->shape[2], Cin = tIn0->shape[3];
      int Cout = tIn1->shape[0], Kh = tIn1->shape[1], Kw = tIn1->shape[2];
      int Ho = tOut0.shape[1], Wo = tOut0.shape[2];
      int padH = node.pad == 0 ? std::max(0, (Ho - 1) * node.sh + Kh - H) : 0;
      int padW = node.pad == 0 ? std::max(0, (Wo - 1) * node.sw + Kw - W) : 0;
      int padTop = padH / 2, padLeft = padW / 2;
      int fStride = Kh * Kw * Cin;
      m.im2col.resize(fStride);
      float* patch = m.im2col.data();

      for (int b = 0; b < B; b++) {
        for (int ho = 0; ho < Ho; ho++) {
          for (int wo = 0; wo < Wo; wo++) {
            for (int kh = 0; kh < Kh; kh++) {
              int hi = ho * node.sh + kh - padTop;
              int pRow = kh * Kw * Cin;
              if (hi < 0 || hi >= H) {
                std::fill(patch + pRow, patch + pRow + Kw * Cin, 0.0f);
                continue;
              }
              int rowOff = (b * H + hi) * W;
              for (int kw = 0; kw < Kw; kw++) {
                int wi = wo * node.sw + kw - padLeft;
                float* pDst = patch + pRow + kw * Cin;
                if (wi < 0 || wi >= W) {
                  std::fill(pDst, pDst + Cin, 0.0f);
                } else {
                  std::memcpy(pDst, vIn0 + (rowOff + wi) * Cin, Cin * sizeof(float));
                }
              }
            }
            float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * Cout;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (hasAvx2Fma) {
              convDot4Avx2(patch, vIn1, vIn2, dst, fStride, Cout, node.act, tOut0);
            } else {
              convDotScalar(patch, vIn1, vIn2, dst, fStride, Cout, node.act, tOut0);
            }
#else
            convDotScalar(patch, vIn1, vIn2, dst, fStride, Cout, node.act, tOut0);
#endif
          }
        }
      }
    } else if (op == "DEPTHWISE_CONV_2D") {
      int B = tIn0->shape[0], H = tIn0->shape[1], W = tIn0->shape[2], Cin = tIn0->shape[3];
      int Kh = tIn1->shape[1], Kw = tIn1->shape[2], Cout = tIn1->shape[3];
      int Ho = tOut0.shape[1], Wo = tOut0.shape[2];
      int padH = node.pad == 0 ? std::max(0, (Ho - 1) * node.sh + Kh - H) : 0;
      int padW = node.pad == 0 ? std::max(0, (Wo - 1) * node.sw + Kw - W) : 0;
      int padTop = padH / 2, padLeft = padW / 2;
      acc.resize(Cout);

      for (int b = 0; b < B; b++) {
        for (int ho = 0; ho < Ho; ho++) {
          for (int wo = 0; wo < Wo; wo++) {
            if (vIn2) std::memcpy(acc.data(), vIn2, Cout * sizeof(float));
            else std::fill(acc.begin(), acc.end(), 0.0f);
            for (int kh = 0; kh < Kh; kh++) {
              int hi = ho * node.sh + kh - padTop;
              if (hi < 0 || hi >= H) continue;
              for (int kw = 0; kw < Kw; kw++) {
                int wi = wo * node.sw + kw - padLeft;
                if (wi < 0 || wi >= W) continue;
                const float* sPtr = vIn0 + ((b * H + hi) * W + wi) * Cin;
                const float* wPtr = vIn1 + (kh * Kw + kw) * Cout;
                for (int c = 0; c < Cout; c++) acc[c] += sPtr[c] * wPtr[c];
              }
            }
            float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * Cout;
            for (int c = 0; c < Cout; c++) dst[c] = applyAct(acc[c], node.act, tOut0);
          }
        }
      }
    } else if (op == "MAX_POOL_2D") {
      int B = tIn0->shape[0], H = tIn0->shape[1], W = tIn0->shape[2], C = tIn0->shape[3];
      int Ho = tOut0.shape[1], Wo = tOut0.shape[2];
      int padH = node.pad == 0 ? std::max(0, (Ho - 1) * node.sh + node.kh - H) : 0;
      int padW = node.pad == 0 ? std::max(0, (Wo - 1) * node.sw + node.kw - W) : 0;
      int padTop = padH / 2, padLeft = padW / 2;
      for (int b = 0; b < B; b++) {
        for (int ho = 0; ho < Ho; ho++) {
          for (int wo = 0; wo < Wo; wo++) {
            float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * C;
            for (int c = 0; c < C; c++) dst[c] = -1e30f;
            for (int y = 0; y < node.kh; y++) {
              int hi = ho * node.sh + y - padTop;
              if (hi < 0 || hi >= H) continue;
              for (int x = 0; x < node.kw; x++) {
                int wi = wo * node.sw + x - padLeft;
                if (wi < 0 || wi >= W) continue;
                const float* sPtr = vIn0 + ((b * H + hi) * W + wi) * C;
                for (int c = 0; c < C; c++) {
                  if (sPtr[c] > dst[c]) dst[c] = sPtr[c];
                }
              }
            }
            for (int c = 0; c < C; c++) dst[c] = applyAct(dst[c] < -1e29f ? 0.0f : dst[c], node.act, tOut0);
          }
        }
      }
    } else if (op == "AVERAGE_POOL_2D") {
      int B = tIn0->shape[0], H = tIn0->shape[1], W = tIn0->shape[2], C = tIn0->shape[3];
      int Ho = tOut0.shape[1], Wo = tOut0.shape[2];
      int padH = node.pad == 0 ? std::max(0, (Ho - 1) * node.sh + node.kh - H) : 0;
      int padW = node.pad == 0 ? std::max(0, (Wo - 1) * node.sw + node.kw - W) : 0;
      int padTop = padH / 2, padLeft = padW / 2;
      for (int b = 0; b < B; b++) {
        for (int ho = 0; ho < Ho; ho++) {
          for (int wo = 0; wo < Wo; wo++) {
            float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * C;
            std::fill(dst, dst + C, 0.0f);
            int cnt = 0;
            for (int y = 0; y < node.kh; y++) {
              int hi = ho * node.sh + y - padTop;
              if (hi < 0 || hi >= H) continue;
              for (int x = 0; x < node.kw; x++) {
                int wi = wo * node.sw + x - padLeft;
                if (wi < 0 || wi >= W) continue;
                const float* sPtr = vIn0 + ((b * H + hi) * W + wi) * C;
                for (int c = 0; c < C; c++) dst[c] += sPtr[c];
                cnt++;
              }
            }
            float inv = cnt > 0 ? 1.0f / cnt : 0.0f;
            for (int c = 0; c < C; c++) dst[c] = applyAct(dst[c] * inv, node.act, tOut0);
          }
        }
      }
    } else if (op == "MEAN") {
      if (tIn0->shape.size() == 4) {
        int B = tIn0->shape[0], H = tIn0->shape[1], W = tIn0->shape[2], C = tIn0->shape[3];
        float inv = 1.0f / static_cast<float>(H * W);
        for (int b = 0; b < B; b++) {
          float* dst = vOut0 + b * C;
          std::fill(dst, dst + C, 0.0f);
          for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
              const float* sPtr = vIn0 + ((b * H + h) * W + w) * C;
              for (int c = 0; c < C; c++) dst[c] += sPtr[c];
            }
          }
          for (int c = 0; c < C; c++) dst[c] *= inv;
        }
      }
    } else if (op == "ADD") {
      size_t n1 = m.workspace[node.inputs[1]].size();
      for (size_t i = 0; i < outN; i++) vOut0[i] = applyAct(vIn0[i] + vIn1[i % n1], node.act, tOut0);
    } else if (op == "MUL") {
      size_t n1 = m.workspace[node.inputs[1]].size();
      for (size_t i = 0; i < outN; i++) vOut0[i] = applyAct(vIn0[i] * vIn1[i % n1], node.act, tOut0);
    } else if (op == "CONCATENATION") {
      size_t off = 0;
      for (int32_t inIdx : node.inputs) {
        if (inIdx < 0) continue;
        const auto& src = m.workspace[inIdx];
        std::memcpy(vOut0 + off, src.data(), src.size() * sizeof(float));
        off += src.size();
      }
    } else if (op == "FULLY_CONNECTED") {
      int Out = tIn1->shape[0], In = tIn1->shape[1];
      for (int o = 0; o < Out; o++) {
        float sum = vIn2 ? vIn2[o] : 0.0f;
        const float* row = vIn1 + o * In;
        for (int i = 0; i < In; i++) sum += vIn0[i] * row[i];
        vOut0[o] = applyAct(sum, node.act, tOut0);
      }
    } else if (op == "SOFTMAX") {
      float mx = vIn0[0];
      for (size_t i = 1; i < outN; i++) if (vIn0[i] > mx) mx = vIn0[i];
      float sum = 0.0f;
      for (size_t i = 0; i < outN; i++) {
        float e = std::exp((vIn0[i] - mx) * node.beta);
        vOut0[i] = e;
        sum += e;
      }
      float inv = 1.0f / sum;
      for (size_t i = 0; i < outN; i++) vOut0[i] *= inv;
    } else if (op == "LSTM") {
      int H = static_cast<int>(m.workspace[node.inputs[1]].size());
      int In = static_cast<int>(m.workspace[node.inputs[0]].size());
      int stride = In + H;
      const float* hPrev = vIn1;
      const float* wt = vIn2;
      const float* bias = m.workspace[node.inputs[3]].data();
      const float* cPrev = m.workspace[node.inputs[4]].data();
      float* hOut = m.workspace[node.outputs[0]].data();
      float* cOut = m.workspace[node.outputs[1]].data();
      acc.resize(4 * H);
      for (int g = 0; g < 4 * H; g++) {
        float s = bias[g];
        const float* row = wt + g * stride;
        for (int i = 0; i < In; i++) s += vIn0[i] * row[i];
        for (int j = 0; j < H; j++) s += hPrev[j] * row[In + j];
        acc[g] = s;
      }
      for (int k = 0; k < H; k++) {
        float iG = 1.0f / (1.0f + std::exp(-acc[k]));
        float jG = std::tanh(acc[H + k]);
        float fG = 1.0f / (1.0f + std::exp(-acc[2 * H + k]));
        float oG = 1.0f / (1.0f + std::exp(-acc[3 * H + k]));
        float c = fG * cPrev[k] + iG * jG;
        cOut[k] = c;
        hOut[k] = oG * std::tanh(c);
      }
    } else if (op == "CUSTOM(Bincount)") {
      std::fill(vOut0, vOut0 + outN, 0.0f);
      size_t n = m.workspace[node.inputs[0]].size();
      for (size_t i = 0; i < n; i++) {
        int idx = static_cast<int>(std::llround(vIn0[i]));
        if (idx >= 0 && static_cast<size_t>(idx) < outN) {
          float w = (vIn2 && i < m.workspace[node.inputs[2]].size()) ? vIn2[i] : 1.0f;
          vOut0[idx] += w;
        }
      }
    } else if (op == "CUSTOM(UnsortedSegmentSum)") {
      std::fill(vOut0, vOut0 + outN, 0.0f);
      const auto& segIds = m.workspace[node.inputs[1]];
      size_t numSegs = segIds.size();
      size_t inner = numSegs > 0 ? m.workspace[node.inputs[0]].size() / numSegs : 1;
      for (size_t i = 0; i < numSegs; i++) {
        int seg = static_cast<int>(std::llround(segIds[i]));
        if (seg >= 0 && (static_cast<size_t>(seg) + 1) * inner <= outN) {
          for (size_t j = 0; j < inner; j++) {
            vOut0[seg * inner + j] += vIn0[i * inner + j];
          }
        }
      }
    } else if (op == "CUSTOM(NGramHash)") {
      std::fill(vOut0, vOut0 + outN, 0.0f);
      size_t n = m.workspace[node.inputs[0]].size();
      for (size_t i = 0; i < std::min(n, outN); i++) {
        uint32_t h = static_cast<uint32_t>(std::llround(vIn0[i])) * 2654435761u;
        vOut0[i] = static_cast<float>(h % 65536u);
      }
    } else if (op == "CUSTOM(KmeansEmbeddingLookup)") {
      std::fill(vOut0, vOut0 + outN, 0.0f);
      if (vIn1 && !m.workspace[node.inputs[1]].empty()) {
        size_t tableN = m.workspace[node.inputs[1]].size();
        size_t nIds = m.workspace[node.inputs[0]].size();
        size_t dim = nIds > 0 ? outN / nIds : outN;
        for (size_t i = 0; i < nIds; i++) {
          size_t idx = static_cast<size_t>(std::max(0LL, std::llround(vIn0[i])));
          if ((idx + 1) * dim <= tableN) {
            std::memcpy(vOut0 + i * dim, vIn1 + idx * dim, dim * sizeof(float));
          }
        }
      }
    }
  }
}

std::mutex g_modelsMutex;
std::unordered_map<uint32_t, std::shared_ptr<TFLiteModel>> g_models;
uint32_t g_nextModelId = 1;

napi_value NapiLoadModel(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  size_t slen = 0;
  napi_get_value_string_utf8(env, args[0], nullptr, 0, &slen);
  std::string path(slen, '\0');
  napi_get_value_string_utf8(env, args[0], path.data(), slen + 1, &slen);

  try {
    std::shared_ptr<TFLiteModel> m = parseModelFile(path);
    uint32_t id = 0;
    {
      std::lock_guard<std::mutex> lock(g_modelsMutex);
      id = g_nextModelId++;
      g_models[id] = m;
    }

    napi_value res, vId, vInputs, vOutputs, vOps;
    napi_create_object(env, &res);
    napi_create_uint32(env, id, &vId);
    napi_set_named_property(env, res, "id", vId);

    auto makeTensorArr = [&](const std::vector<int32_t>& indices) {
      napi_value arr;
      napi_create_array_with_length(env, indices.size(), &arr);
      for (size_t i = 0; i < indices.size(); i++) {
        const auto& t = m->tensors[indices[i]];
        napi_value obj, idxVal, shapeArr, typeVal;
        napi_create_object(env, &obj);
        napi_create_int32(env, indices[i], &idxVal);
        napi_create_array_with_length(env, t.shape.size(), &shapeArr);
        for (size_t d = 0; d < t.shape.size(); d++) {
          napi_value dv;
          napi_create_int32(env, t.shape[d], &dv);
          napi_set_element(env, shapeArr, d, dv);
        }
        napi_create_uint32(env, t.typeId, &typeVal);
        napi_set_named_property(env, obj, "idx", idxVal);
        napi_set_named_property(env, obj, "shape", shapeArr);
        napi_set_named_property(env, obj, "typeId", typeVal);
        napi_set_element(env, arr, i, obj);
      }
      return arr;
    };

    vInputs = makeTensorArr(m->inputs);
    vOutputs = makeTensorArr(m->outputs);
    napi_create_array_with_length(env, m->ops.size(), &vOps);
    for (size_t i = 0; i < m->ops.size(); i++) {
      napi_value s;
      napi_create_string_utf8(env, m->ops[i].opName.c_str(), NAPI_AUTO_LENGTH, &s);
      napi_set_element(env, vOps, i, s);
    }

    napi_set_named_property(env, res, "inputs", vInputs);
    napi_set_named_property(env, res, "outputs", vOutputs);
    napi_set_named_property(env, res, "ops", vOps);
    return res;
  } catch (const std::exception& e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}

napi_value NapiRunModel(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  uint32_t id = 0;
  napi_get_value_uint32(env, args[0], &id);
  std::shared_ptr<TFLiteModel> mPtr;
  {
    std::lock_guard<std::mutex> lock(g_modelsMutex);
    auto it = g_models.find(id);
    if (it != g_models.end()) mPtr = it->second;
  }
  if (!mPtr) {
    napi_throw_error(env, nullptr, "Unknown model id");
    return nullptr;
  }
  TFLiteModel& m = *mPtr;

  napi_value keys;
  napi_get_property_names(env, args[1], &keys);
  uint32_t klen = 0;
  napi_get_array_length(env, keys, &klen);
  for (uint32_t i = 0; i < klen; i++) {
    napi_value k, v, kNum;
    napi_get_element(env, keys, i, &k);
    napi_get_property(env, args[1], k, &v);
    napi_coerce_to_number(env, k, &kNum);
    int32_t tIdx = -1;
    napi_get_value_int32(env, kNum, &tIdx);
    void* data = nullptr;
    size_t blen = 0;
    napi_typedarray_type ttype;
    napi_get_typedarray_info(env, v, &ttype, &blen, &data, nullptr, nullptr);
    if (tIdx >= 0 && static_cast<size_t>(tIdx) < m.workspace.size() && ttype == napi_float32_array) {
      size_t cp = std::min(blen, m.workspace[tIdx].size());
      std::memcpy(m.workspace[tIdx].data(), data, cp * sizeof(float));
    }
  }

  executeModel(m);

  napi_value outObj;
  napi_create_object(env, &outObj);
  for (int32_t outIdx : m.outputs) {
    const auto& vec = m.workspace[outIdx];
    napi_value ab, ta;
    void* abData = nullptr;
    napi_create_arraybuffer(env, vec.size() * sizeof(float), &abData, &ab);
    std::memcpy(abData, vec.data(), vec.size() * sizeof(float));
    napi_create_typedarray(env, napi_float32_array, vec.size(), ab, 0, &ta);
    napi_value keyVal;
    napi_create_int32(env, outIdx, &keyVal);
    napi_set_property(env, outObj, keyVal, ta);
  }
  return outObj;
}

#ifdef _WIN32
void ensureGdiPlus() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    Gdiplus::GdiplusStartupInput input;
    ULONG_PTR token = 0;
    Gdiplus::GdiplusStartup(&token, &input, nullptr);
  });
}

napi_value NapiDecodeImage(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  size_t slen = 0;
  napi_get_value_string_utf8(env, args[0], nullptr, 0, &slen);
  std::string pathUtf8(slen, '\0');
  napi_get_value_string_utf8(env, args[0], pathUtf8.data(), slen + 1, &slen);

  ensureGdiPlus();
  int wlen = MultiByteToWideChar(CP_UTF8, 0, pathUtf8.c_str(), -1, nullptr, 0);
  std::wstring wpath(wlen, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, pathUtf8.c_str(), -1, wpath.data(), wlen);

  Gdiplus::Bitmap bmp(wpath.c_str());
  if (bmp.GetLastStatus() != Gdiplus::Ok) {
    napi_throw_error(env, nullptr, ("Failed to decode image: " + pathUtf8).c_str());
    return nullptr;
  }

  UINT w = bmp.GetWidth();
  UINT h = bmp.GetHeight();
  Gdiplus::Rect rect(0, 0, w, h);
  Gdiplus::BitmapData bd;
  if (bmp.LockBits(&rect, Gdiplus::ImageLockModeRead, PixelFormat32bppARGB, &bd) != Gdiplus::Ok) {
    napi_throw_error(env, nullptr, "LockBits failed");
    return nullptr;
  }

  size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
  napi_value abGray, abMax, taGray, taMax;
  void* pGray = nullptr;
  void* pMax = nullptr;
  napi_create_arraybuffer(env, n, &pGray, &abGray);
  napi_create_arraybuffer(env, n, &pMax, &abMax);
  uint8_t* dstGray = static_cast<uint8_t*>(pGray);
  uint8_t* dstMax = static_cast<uint8_t*>(pMax);

  const uint8_t* base = static_cast<const uint8_t*>(bd.Scan0);
  int stride = bd.Stride;
  for (UINT y = 0; y < h; y++) {
    const uint8_t* row = base + static_cast<size_t>(y) * stride;
    size_t outOff = static_cast<size_t>(y) * w;
    for (UINT x = 0; x < w; x++) {
      uint8_t b = row[x * 4 + 0];
      uint8_t g = row[x * 4 + 1];
      uint8_t r = row[x * 4 + 2];
      // Fast integer luma: (77*R + 150*G + 29*B + 128) >> 8
      dstGray[outOff + x] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
      uint8_t mx = r > g ? r : g;
      dstMax[outOff + x] = mx > b ? mx : b;
    }
  }
  bmp.UnlockBits(&bd);

  napi_create_typedarray(env, napi_uint8_array, n, abGray, 0, &taGray);
  napi_create_typedarray(env, napi_uint8_array, n, abMax, 0, &taMax);

  napi_value res, vW, vH;
  napi_create_object(env, &res);
  napi_create_uint32(env, w, &vW);
  napi_create_uint32(env, h, &vH);
  napi_set_named_property(env, res, "width", vW);
  napi_set_named_property(env, res, "height", vH);
  napi_set_named_property(env, res, "gray", taGray);
  napi_set_named_property(env, res, "maxRgb", taMax);
  return res;
}
#else
napi_value NapiDecodeImage(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  size_t slen = 0;
  napi_get_value_string_utf8(env, args[0], nullptr, 0, &slen);
  std::string pathUtf8(slen, '\0');
  napi_get_value_string_utf8(env, args[0], pathUtf8.data(), slen + 1, &slen);

  int w = 0, h = 0, ch = 0;
  uint8_t* rgb = stbi_load(pathUtf8.c_str(), &w, &h, &ch, 3);
  if (!rgb) {
    napi_throw_error(env, nullptr, ("Failed to decode image: " + pathUtf8).c_str());
    return nullptr;
  }

  size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
  napi_value abGray, abMax, taGray, taMax;
  void* pGray = nullptr;
  void* pMax = nullptr;
  napi_create_arraybuffer(env, n, &pGray, &abGray);
  napi_create_arraybuffer(env, n, &pMax, &abMax);
  uint8_t* dstGray = static_cast<uint8_t*>(pGray);
  uint8_t* dstMax = static_cast<uint8_t*>(pMax);

  for (size_t i = 0; i < n; i++) {
    uint8_t r = rgb[i * 3 + 0];
    uint8_t g = rgb[i * 3 + 1];
    uint8_t b = rgb[i * 3 + 2];
    dstGray[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
    uint8_t mx = r > g ? r : g;
    dstMax[i] = mx > b ? mx : b;
  }
  stbi_image_free(rgb);

  napi_create_typedarray(env, napi_uint8_array, n, abGray, 0, &taGray);
  napi_create_typedarray(env, napi_uint8_array, n, abMax, 0, &taMax);

  napi_value res, vW, vH;
  napi_create_object(env, &res);
  napi_create_uint32(env, static_cast<uint32_t>(w), &vW);
  napi_create_uint32(env, static_cast<uint32_t>(h), &vH);
  napi_set_named_property(env, res, "width", vW);
  napi_set_named_property(env, res, "height", vH);
  napi_set_named_property(env, res, "gray", taGray);
  napi_set_named_property(env, res, "maxRgb", taMax);
  return res;
}
#endif

napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    {"loadModel", nullptr, NapiLoadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runModel", nullptr, NapiRunModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"decodeImage", nullptr, NapiDecodeImage, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, 3, desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)

} // namespace
