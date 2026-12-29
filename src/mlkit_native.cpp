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

enum class OpKind : uint8_t {
  COPY,
  RELU,
  RELU6,
  LOGISTIC,
  HARD_SWISH,
  EXP,
  SPACE_TO_DEPTH,
  CONV_2D,
  DEPTHWISE_CONV_2D,
  MAX_POOL_2D,
  AVERAGE_POOL_2D,
  MEAN,
  ADD,
  MUL,
  CONCATENATION,
  FULLY_CONNECTED,
  SOFTMAX,
  LSTM,
  CUSTOM_BINCOUNT,
  CUSTOM_UNSORTED_SEG_SUM,
  CUSTOM_NGRAM_HASH,
  CUSTOM_KMEANS_LOOKUP,
  OTHER,
};

struct OpNode {
  int32_t builtin = 0;
  OpKind kind = OpKind::OTHER;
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
  // Precomputed execution metadata (eliminates per-call checks & shape indirection)
  bool doRelu = false;
  bool doRelu6 = false;
  bool isPointwise = false;
  bool isPacked1x1 = false;
  int32_t B = 0, H = 0, W = 0, Cin = 0, Cout = 0, Ho = 0, Wo = 0, padTop = 0, padLeft = 0;
  const float* pIn0 = nullptr;
  const float* pIn1 = nullptr;
  const float* pIn2 = nullptr;
  float* pOut0 = nullptr;
  size_t outN = 0;
};

static inline OpKind classifyOp(const std::string& op) {
  if (op == "QUANTIZE" || op == "DEQUANTIZE" || op == "RESHAPE" || op == "CAST") return OpKind::COPY;
  if (op == "RELU") return OpKind::RELU;
  if (op == "RELU6") return OpKind::RELU6;
  if (op == "LOGISTIC") return OpKind::LOGISTIC;
  if (op == "HARD_SWISH") return OpKind::HARD_SWISH;
  if (op == "EXP") return OpKind::EXP;
  if (op == "SPACE_TO_DEPTH") return OpKind::SPACE_TO_DEPTH;
  if (op == "CONV_2D") return OpKind::CONV_2D;
  if (op == "DEPTHWISE_CONV_2D") return OpKind::DEPTHWISE_CONV_2D;
  if (op == "MAX_POOL_2D") return OpKind::MAX_POOL_2D;
  if (op == "AVERAGE_POOL_2D") return OpKind::AVERAGE_POOL_2D;
  if (op == "MEAN") return OpKind::MEAN;
  if (op == "ADD") return OpKind::ADD;
  if (op == "MUL") return OpKind::MUL;
  if (op == "CONCATENATION") return OpKind::CONCATENATION;
  if (op == "FULLY_CONNECTED") return OpKind::FULLY_CONNECTED;
  if (op == "SOFTMAX") return OpKind::SOFTMAX;
  if (op == "LSTM") return OpKind::LSTM;
  if (op == "CUSTOM(Bincount)") return OpKind::CUSTOM_BINCOUNT;
  if (op == "CUSTOM(UnsortedSegmentSum)") return OpKind::CUSTOM_UNSORTED_SEG_SUM;
  if (op == "CUSTOM(NGramHash)") return OpKind::CUSTOM_NGRAM_HASH;
  if (op == "CUSTOM(KmeansEmbeddingLookup)") return OpKind::CUSTOM_KMEANS_LOOKUP;
  return OpKind::OTHER;
}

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
    if (m->tensors[i].hasConstData) m->workspace[i] = std::move(m->tensors[i].constData);
    else m->workspace[i].resize(m->tensors[i].numElements(), 0.0f);
  }

  // Count weight tensor references so in-place packing is guaranteed safe
  std::vector<int> wtUseCount(m->tensors.size(), 0);
  for (const auto& node : m->ops) {
    if (node.inputs.size() > 1 && node.inputs[1] >= 0) wtUseCount[node.inputs[1]]++;
  }

  // Precompute OpNode metadata and pack 1x1 CONV_2D weights into [Cout/8][K][8] panels
  for (auto& node : m->ops) {
    node.kind = classifyOp(node.opName);
    const Tensor* tIn0 = (!node.inputs.empty() && node.inputs[0] >= 0) ? &m->tensors[node.inputs[0]] : nullptr;
    const Tensor* tIn1 = (node.inputs.size() > 1 && node.inputs[1] >= 0) ? &m->tensors[node.inputs[1]] : nullptr;
    const Tensor& tOut0 = m->tensors[node.outputs[0]];

    const bool needQClamp = tOut0.typeId == 3 && !tOut0.zps.empty() && tOut0.zps[0] == 0 &&
        !tOut0.scales.empty() && std::abs(tOut0.scales[0] * 255.0f - 6.0f) < 0.05f;
    node.doRelu6 = (node.act == 3) || needQClamp;
    node.doRelu = (!node.doRelu6) && (node.act == 1);

    if (tIn0 && tIn0->shape.size() == 4) {
      node.B = tIn0->shape[0]; node.H = tIn0->shape[1]; node.W = tIn0->shape[2]; node.Cin = tIn0->shape[3];
    }
    if (tOut0.shape.size() == 4) {
      node.Ho = tOut0.shape[1]; node.Wo = tOut0.shape[2];
    }

    if (node.kind == OpKind::CONV_2D && tIn0 && tIn1 && tIn1->shape.size() == 4) {
      node.Cout = tIn1->shape[0]; node.kh = tIn1->shape[1]; node.kw = tIn1->shape[2];
      int padH = node.pad == 0 ? std::max(0, (node.Ho - 1) * node.sh + node.kh - node.H) : 0;
      int padW = node.pad == 0 ? std::max(0, (node.Wo - 1) * node.sw + node.kw - node.W) : 0;
      node.padTop = padH / 2;
      node.padLeft = padW / 2;
      node.isPointwise = (node.kh == 1 && node.kw == 1 && node.sh == 1 && node.sw == 1 &&
                          node.padTop == 0 && node.padLeft == 0 && node.Ho == node.H && node.Wo == node.W);
      int wtIdx = node.inputs[1];
      if (node.isPointwise && node.Cout >= 8 && (node.Cout & 7) == 0 &&
          wtIdx >= 0 && wtUseCount[wtIdx] == 1 && m->tensors[wtIdx].hasConstData) {
        auto& wVec = m->workspace[wtIdx];
        const int K = node.Cin;
        const int Cout = node.Cout;
        std::vector<float> packed(static_cast<size_t>(Cout) * K);
        const int blocks = Cout >> 3;
        for (int cb = 0; cb < blocks; cb++) {
          const int cBase = cb << 3;
          for (int k = 0; k < K; k++) {
            float* dst = packed.data() + ((cb * K) + k) * 8;
            for (int r = 0; r < 8; r++) {
              dst[r] = wVec[(cBase + r) * K + k];
            }
          }
        }
        wVec = std::move(packed);
        node.isPacked1x1 = true;
      }
    } else if (node.kind == OpKind::DEPTHWISE_CONV_2D && tIn0 && tIn1 && tIn1->shape.size() == 4) {
      node.kh = tIn1->shape[1]; node.kw = tIn1->shape[2]; node.Cout = tIn1->shape[3];
      int padH = node.pad == 0 ? std::max(0, (node.Ho - 1) * node.sh + node.kh - node.H) : 0;
      int padW = node.pad == 0 ? std::max(0, (node.Wo - 1) * node.sw + node.kw - node.W) : 0;
      node.padTop = padH / 2;
      node.padLeft = padW / 2;
    } else if ((node.kind == OpKind::MAX_POOL_2D || node.kind == OpKind::AVERAGE_POOL_2D) && tIn0) {
      int padH = node.pad == 0 ? std::max(0, (node.Ho - 1) * node.sh + node.kh - node.H) : 0;
      int padW = node.pad == 0 ? std::max(0, (node.Wo - 1) * node.sw + node.kw - node.W) : 0;
      node.padTop = padH / 2;
      node.padLeft = padW / 2;
    } else if (node.kind == OpKind::FULLY_CONNECTED && tIn1 && tIn1->shape.size() == 2) {
      node.Cout = tIn1->shape[0];
      node.Cin = tIn1->shape[1];
    }

    node.pIn0 = (!node.inputs.empty() && node.inputs[0] >= 0) ? m->workspace[node.inputs[0]].data() : nullptr;
    node.pIn1 = (node.inputs.size() > 1 && node.inputs[1] >= 0) ? m->workspace[node.inputs[1]].data() : nullptr;
    node.pIn2 = (node.inputs.size() > 2 && node.inputs[2] >= 0) ? m->workspace[node.inputs[2]].data() : nullptr;
    node.pOut0 = m->workspace[node.outputs[0]].data();
    node.outN = m->workspace[node.outputs[0]].size();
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
  const bool needQClamp = outT.typeId == 3 && !outT.zps.empty() && outT.zps[0] == 0 &&
      !outT.scales.empty() && std::abs(outT.scales[0] * 255.0f - 6.0f) < 0.05f;
  const bool doRelu6 = (act == 3) || needQClamp;
  const bool doRelu = (!doRelu6) && (act == 1);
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
    if (doRelu6) {
      r0 = r0 < 0.0f ? 0.0f : (r0 > 6.0f ? 6.0f : r0);
      r1 = r1 < 0.0f ? 0.0f : (r1 > 6.0f ? 6.0f : r1);
      r2 = r2 < 0.0f ? 0.0f : (r2 > 6.0f ? 6.0f : r2);
      r3 = r3 < 0.0f ? 0.0f : (r3 > 6.0f ? 6.0f : r3);
    } else if (doRelu) {
      if (r0 < 0.0f) r0 = 0.0f;
      if (r1 < 0.0f) r1 = 0.0f;
      if (r2 < 0.0f) r2 = 0.0f;
      if (r3 < 0.0f) r3 = 0.0f;
    }
    dst[co + 0] = r0;
    dst[co + 1] = r1;
    dst[co + 2] = r2;
    dst[co + 3] = r3;
  }
  for (; co < Cout; co++) {
    const float* w = wt + co * K;
    __m256 s0 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < K; k += 8) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(patch + k), _mm256_loadu_ps(w + k), s0);
    }
    float r = (bias ? bias[co] : 0.0f) + hsum256(s0);
    for (; k < K; k++) r += patch[k] * w[k];
    dst[co] = doRelu6 ? (r < 0.0f ? 0.0f : (r > 6.0f ? 6.0f : r)) : (doRelu ? (r < 0.0f ? 0.0f : r) : r);
  }
}

__attribute__((target("avx2,fma")))
void fcAvx2(const float* in, const float* wt, const float* bias, float* dst, int In, int Out, uint8_t act, const Tensor& outT) {
  convDot4Avx2(in, wt, bias, dst, In, Out, act, outT);
}

__attribute__((target("avx2,fma")))
void lstmMatVecAvx2(const float* x, const float* hPrev, const float* wt, const float* bias, float* acc, int In, int H) {
  const int stride = In + H;
  const int G = 4 * H;
  int g = 0;
  for (; g + 3 < G; g += 4) {
    const float* w0 = wt + (g + 0) * stride;
    const float* w1 = wt + (g + 1) * stride;
    const float* w2 = wt + (g + 2) * stride;
    const float* w3 = wt + (g + 3) * stride;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < In; i += 8) {
      __m256 xv = _mm256_loadu_ps(x + i);
      s0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + i), s0);
      s1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w1 + i), s1);
      s2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w2 + i), s2);
      s3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w3 + i), s3);
    }
    int j = 0;
    for (; j + 7 < H; j += 8) {
      __m256 hv = _mm256_loadu_ps(hPrev + j);
      s0 = _mm256_fmadd_ps(hv, _mm256_loadu_ps(w0 + In + j), s0);
      s1 = _mm256_fmadd_ps(hv, _mm256_loadu_ps(w1 + In + j), s1);
      s2 = _mm256_fmadd_ps(hv, _mm256_loadu_ps(w2 + In + j), s2);
      s3 = _mm256_fmadd_ps(hv, _mm256_loadu_ps(w3 + In + j), s3);
    }
    float r0 = bias[g + 0] + hsum256(s0);
    float r1 = bias[g + 1] + hsum256(s1);
    float r2 = bias[g + 2] + hsum256(s2);
    float r3 = bias[g + 3] + hsum256(s3);
    for (; i < In; i++) {
      float xv = x[i];
      r0 += xv * w0[i]; r1 += xv * w1[i]; r2 += xv * w2[i]; r3 += xv * w3[i];
    }
    for (; j < H; j++) {
      float hv = hPrev[j];
      r0 += hv * w0[In + j]; r1 += hv * w1[In + j]; r2 += hv * w2[In + j]; r3 += hv * w3[In + j];
    }
    acc[g + 0] = r0; acc[g + 1] = r1; acc[g + 2] = r2; acc[g + 3] = r3;
  }
  for (; g < G; g++) {
    const float* row = wt + g * stride;
    float s = bias[g];
    for (int i = 0; i < In; i++) s += x[i] * row[i];
    for (int j = 0; j < H; j++) s += hPrev[j] * row[In + j];
    acc[g] = s;
  }
}

__attribute__((target("avx2,fma")))
void conv1x1PackedSgemmAvx2(const float* src, const float* wPacked, const float* bias, float* dst,
                            int pixels, int K, int Cout, bool doRelu, bool doRelu6) {
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vSix = _mm256_set1_ps(6.0f);
  const int blocks8 = Cout >> 3;

  // Tile 4 pixels x 16 output channels (8 YMM accumulators, zero hsum256!)
  int cb = 0;
  for (; cb + 1 < blocks8; cb += 2) {
    const float* wp0 = wPacked + (cb * K) * 8;
    const float* wp1 = wp0 + K * 8;
    const __m256 b0 = bias ? _mm256_loadu_ps(bias + cb * 8) : vZero;
    const __m256 b1 = bias ? _mm256_loadu_ps(bias + (cb + 1) * 8) : vZero;

    int p = 0;
    for (; p + 3 < pixels; p += 4) {
      __m256 c00 = b0, c01 = b1;
      __m256 c10 = b0, c11 = b1;
      __m256 c20 = b0, c21 = b1;
      __m256 c30 = b0, c31 = b1;
      const float* s0 = src + (p + 0) * K;
      const float* s1 = src + (p + 1) * K;
      const float* s2 = src + (p + 2) * K;
      const float* s3 = src + (p + 3) * K;

      for (int k = 0; k < K; k++) {
        const __m256 w0 = _mm256_loadu_ps(wp0 + k * 8);
        const __m256 w1 = _mm256_loadu_ps(wp1 + k * 8);
        const __m256 p0 = _mm256_set1_ps(s0[k]);
        c00 = _mm256_fmadd_ps(p0, w0, c00);
        c01 = _mm256_fmadd_ps(p0, w1, c01);
        const __m256 p1 = _mm256_set1_ps(s1[k]);
        c10 = _mm256_fmadd_ps(p1, w0, c10);
        c11 = _mm256_fmadd_ps(p1, w1, c11);
        const __m256 p2 = _mm256_set1_ps(s2[k]);
        c20 = _mm256_fmadd_ps(p2, w0, c20);
        c21 = _mm256_fmadd_ps(p2, w1, c21);
        const __m256 p3 = _mm256_set1_ps(s3[k]);
        c30 = _mm256_fmadd_ps(p3, w0, c30);
        c31 = _mm256_fmadd_ps(p3, w1, c31);
      }

      if (doRelu6) {
        c00 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c00));
        c01 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c01));
        c10 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c10));
        c11 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c11));
        c20 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c20));
        c21 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c21));
        c30 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c30));
        c31 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c31));
      } else if (doRelu) {
        c00 = _mm256_max_ps(vZero, c00); c01 = _mm256_max_ps(vZero, c01);
        c10 = _mm256_max_ps(vZero, c10); c11 = _mm256_max_ps(vZero, c11);
        c20 = _mm256_max_ps(vZero, c20); c21 = _mm256_max_ps(vZero, c21);
        c30 = _mm256_max_ps(vZero, c30); c31 = _mm256_max_ps(vZero, c31);
      }

      const int cOff = cb * 8;
      _mm256_storeu_ps(dst + (p + 0) * Cout + cOff, c00);
      _mm256_storeu_ps(dst + (p + 0) * Cout + cOff + 8, c01);
      _mm256_storeu_ps(dst + (p + 1) * Cout + cOff, c10);
      _mm256_storeu_ps(dst + (p + 1) * Cout + cOff + 8, c11);
      _mm256_storeu_ps(dst + (p + 2) * Cout + cOff, c20);
      _mm256_storeu_ps(dst + (p + 2) * Cout + cOff + 8, c21);
      _mm256_storeu_ps(dst + (p + 3) * Cout + cOff, c30);
      _mm256_storeu_ps(dst + (p + 3) * Cout + cOff + 8, c31);
    }

    for (; p < pixels; p++) {
      __m256 c0 = b0, c1 = b1;
      const float* s = src + p * K;
      for (int k = 0; k < K; k++) {
        const __m256 pv = _mm256_set1_ps(s[k]);
        c0 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(wp0 + k * 8), c0);
        c1 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(wp1 + k * 8), c1);
      }
      if (doRelu6) {
        c0 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c0));
        c1 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c1));
      } else if (doRelu) {
        c0 = _mm256_max_ps(vZero, c0);
        c1 = _mm256_max_ps(vZero, c1);
      }
      _mm256_storeu_ps(dst + p * Cout + cb * 8, c0);
      _mm256_storeu_ps(dst + p * Cout + cb * 8 + 8, c1);
    }
  }

  // Remaining single 8-channel block (if Cout % 16 == 8)
  for (; cb < blocks8; cb++) {
    const float* wp0 = wPacked + (cb * K) * 8;
    const __m256 b0 = bias ? _mm256_loadu_ps(bias + cb * 8) : vZero;
    for (int p = 0; p < pixels; p++) {
      __m256 c0 = b0;
      const float* s = src + p * K;
      for (int k = 0; k < K; k++) {
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(s[k]), _mm256_loadu_ps(wp0 + k * 8), c0);
      }
      if (doRelu6) c0 = _mm256_min_ps(vSix, _mm256_max_ps(vZero, c0));
      else if (doRelu) c0 = _mm256_max_ps(vZero, c0);
      _mm256_storeu_ps(dst + p * Cout + cb * 8, c0);
    }
  }
}

void conv1x1PackedScalar(const float* src, const float* wPacked, const float* bias, float* dst,
                         int pixels, int K, int Cout, bool doRelu, bool doRelu6) {
  const int blocks8 = Cout >> 3;
  for (int p = 0; p < pixels; p++) {
    const float* s = src + p * K;
    float* d = dst + p * Cout;
    for (int cb = 0; cb < blocks8; cb++) {
      const float* wp = wPacked + (cb * K) * 8;
      float r[8];
      for (int q = 0; q < 8; q++) r[q] = bias ? bias[cb * 8 + q] : 0.0f;
      for (int k = 0; k < K; k++) {
        float sv = s[k];
        const float* wk = wp + k * 8;
        for (int q = 0; q < 8; q++) r[q] += sv * wk[q];
      }
      for (int q = 0; q < 8; q++) {
        float v = r[q];
        if (doRelu6) v = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
        else if (doRelu && v < 0.0f) v = 0.0f;
        d[cb * 8 + q] = v;
      }
    }
  }
}

__attribute__((target("avx2,fma")))
void applyActAvx2(float* dst, int C, bool doRelu, bool doRelu6) {
  if (!doRelu && !doRelu6) return;
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vSix = _mm256_set1_ps(6.0f);
  int c = 0;
  if (doRelu6) {
    for (; c + 7 < C; c += 8) {
      __m256 v = _mm256_loadu_ps(dst + c);
      _mm256_storeu_ps(dst + c, _mm256_min_ps(vSix, _mm256_max_ps(vZero, v)));
    }
    for (; c < C; c++) dst[c] = dst[c] < 0.0f ? 0.0f : (dst[c] > 6.0f ? 6.0f : dst[c]);
  } else {
    for (; c + 7 < C; c += 8) {
      __m256 v = _mm256_loadu_ps(dst + c);
      _mm256_storeu_ps(dst + c, _mm256_max_ps(vZero, v));
    }
    for (; c < C; c++) if (dst[c] < 0.0f) dst[c] = 0.0f;
  }
}

__attribute__((target("avx2,fma")))
void dwAccumAvx2(float* acc, const float* sPtr, const float* wPtr, int C) {
  int c = 0;
  for (; c + 7 < C; c += 8) {
    __m256 av = _mm256_loadu_ps(acc + c);
    av = _mm256_fmadd_ps(_mm256_loadu_ps(sPtr + c), _mm256_loadu_ps(wPtr + c), av);
    _mm256_storeu_ps(acc + c, av);
  }
  for (; c < C; c++) acc[c] += sPtr[c] * wPtr[c];
}

__attribute__((target("avx2,fma")))
void maxPoolRowAvx2(float* dst, const float* sPtr, int C) {
  int c = 0;
  for (; c + 7 < C; c += 8) {
    __m256 dv = _mm256_loadu_ps(dst + c);
    __m256 sv = _mm256_loadu_ps(sPtr + c);
    _mm256_storeu_ps(dst + c, _mm256_max_ps(dv, sv));
  }
  for (; c < C; c++) if (sPtr[c] > dst[c]) dst[c] = sPtr[c];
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

    const float* vIn0 = node.pIn0;
    const float* vIn1 = node.pIn1;
    const float* vIn2 = node.pIn2;
    float* vOut0 = node.pOut0;
    size_t outN = node.outN;

    switch (node.kind) {
      case OpKind::COPY:
        std::memcpy(vOut0, vIn0, std::min(outN, m.workspace[node.inputs[0]].size()) * sizeof(float));
        break;
      case OpKind::RELU:
        for (size_t i = 0; i < outN; i++) vOut0[i] = vIn0[i] > 0.0f ? vIn0[i] : 0.0f;
        break;
      case OpKind::RELU6:
        for (size_t i = 0; i < outN; i++) vOut0[i] = std::min(6.0f, std::max(0.0f, vIn0[i]));
        break;
      case OpKind::LOGISTIC:
        for (size_t i = 0; i < outN; i++) vOut0[i] = 1.0f / (1.0f + std::exp(-vIn0[i]));
        break;
      case OpKind::HARD_SWISH:
        for (size_t i = 0; i < outN; i++) {
          float x = vIn0[i];
          vOut0[i] = x * std::min(6.0f, std::max(0.0f, x + 3.0f)) / 6.0f;
        }
        break;
      case OpKind::EXP:
        for (size_t i = 0; i < outN; i++) vOut0[i] = std::exp(vIn0[i]);
        break;
      case OpKind::SPACE_TO_DEPTH: {
        const int B = node.B, H = node.H, W = node.W, C = node.Cin;
        const int bs = node.blockSize, Ho = H / bs, Wo = W / bs, Co = C * bs * bs;
        for (int b = 0; b < B; b++) {
          for (int h = 0; h < H; h++) {
            const int ho = h / bs, bh = h % bs;
            for (int w = 0; w < W; w++) {
              const int wo = w / bs, bw = w % bs;
              const float* src = vIn0 + ((b * H + h) * W + w) * C;
              float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * Co + (bh * bs + bw) * C;
              if (C == 1) *dst = *src;
              else std::memcpy(dst, src, C * sizeof(float));
            }
          }
        }
        break;
      }
      case OpKind::CONV_2D: {
        const int B = node.B, H = node.H, W = node.W, Cin = node.Cin;
        const int Cout = node.Cout, Kh = node.kh, Kw = node.kw;
        const int Ho = node.Ho, Wo = node.Wo;
        if (node.isPacked1x1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
          if (hasAvx2Fma) {
            conv1x1PackedSgemmAvx2(vIn0, vIn1, vIn2, vOut0, B * H * W, Cin, Cout, node.doRelu, node.doRelu6);
          } else {
            conv1x1PackedScalar(vIn0, vIn1, vIn2, vOut0, B * H * W, Cin, Cout, node.doRelu, node.doRelu6);
          }
#else
          conv1x1PackedScalar(vIn0, vIn1, vIn2, vOut0, B * H * W, Cin, Cout, node.doRelu, node.doRelu6);
#endif
        } else if (node.isPointwise) {
          const int pixels = B * H * W;
          for (int p = 0; p < pixels; p++) {
            const float* src = vIn0 + p * Cin;
            float* dst = vOut0 + p * Cout;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (hasAvx2Fma) convDot4Avx2(src, vIn1, vIn2, dst, Cin, Cout, node.act, tOut0);
            else convDotScalar(src, vIn1, vIn2, dst, Cin, Cout, node.act, tOut0);
#else
            convDotScalar(src, vIn1, vIn2, dst, Cin, Cout, node.act, tOut0);
#endif
          }
        } else {
          const int padTop = node.padTop, padLeft = node.padLeft;
          const int fStride = Kh * Kw * Cin;
          m.im2col.resize(fStride);
          float* patch = m.im2col.data();
          for (int b = 0; b < B; b++) {
            for (int ho = 0; ho < Ho; ho++) {
              for (int wo = 0; wo < Wo; wo++) {
                for (int kh = 0; kh < Kh; kh++) {
                  const int hi = ho * node.sh + kh - padTop;
                  const int pRow = kh * Kw * Cin;
                  if (hi < 0 || hi >= H) {
                    std::fill(patch + pRow, patch + pRow + Kw * Cin, 0.0f);
                    continue;
                  }
                  const int rowOff = (b * H + hi) * W;
                  for (int kw = 0; kw < Kw; kw++) {
                    const int wi = wo * node.sw + kw - padLeft;
                    float* pDst = patch + pRow + kw * Cin;
                    if (wi < 0 || wi >= W) std::fill(pDst, pDst + Cin, 0.0f);
                    else std::memcpy(pDst, vIn0 + (rowOff + wi) * Cin, Cin * sizeof(float));
                  }
                }
                float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * Cout;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (hasAvx2Fma) convDot4Avx2(patch, vIn1, vIn2, dst, fStride, Cout, node.act, tOut0);
                else convDotScalar(patch, vIn1, vIn2, dst, fStride, Cout, node.act, tOut0);
#else
                convDotScalar(patch, vIn1, vIn2, dst, fStride, Cout, node.act, tOut0);
#endif
              }
            }
          }
        }
        break;
      }
      case OpKind::DEPTHWISE_CONV_2D: {
        const int B = node.B, H = node.H, W = node.W, Cin = node.Cin;
        const int Kh = node.kh, Kw = node.kw, Cout = node.Cout;
        const int Ho = node.Ho, Wo = node.Wo;
        const int padTop = node.padTop, padLeft = node.padLeft;
        const bool sameC = (Cin == Cout);
        for (int b = 0; b < B; b++) {
          for (int ho = 0; ho < Ho; ho++) {
            for (int wo = 0; wo < Wo; wo++) {
              float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * Cout;
              if (vIn2) std::memcpy(dst, vIn2, Cout * sizeof(float));
              else std::fill(dst, dst + Cout, 0.0f);
              for (int kh = 0; kh < Kh; kh++) {
                const int hi = ho * node.sh + kh - padTop;
                if (hi < 0 || hi >= H) continue;
                const int rowBase = (b * H + hi) * W;
                const int kBase = kh * Kw;
                for (int kw = 0; kw < Kw; kw++) {
                  const int wi = wo * node.sw + kw - padLeft;
                  if (wi < 0 || wi >= W) continue;
                  const float* sPtr = vIn0 + (rowBase + wi) * Cin;
                  const float* wPtr = vIn1 + (kBase + kw) * Cout;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                  if (hasAvx2Fma && sameC) dwAccumAvx2(dst, sPtr, wPtr, Cout);
                  else for (int c = 0; c < Cout; c++) dst[c] += sPtr[c] * wPtr[c];
#else
                  for (int c = 0; c < Cout; c++) dst[c] += sPtr[c] * wPtr[c];
#endif
                }
              }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
              if (hasAvx2Fma) applyActAvx2(dst, Cout, node.doRelu, node.doRelu6);
              else for (int c = 0; c < Cout; c++) dst[c] = applyAct(dst[c], node.act, tOut0);
#else
              for (int c = 0; c < Cout; c++) dst[c] = applyAct(dst[c], node.act, tOut0);
#endif
            }
          }
        }
        break;
      }
      case OpKind::MAX_POOL_2D: {
        const int B = node.B, H = node.H, W = node.W, C = node.Cin;
        const int Ho = node.Ho, Wo = node.Wo, padTop = node.padTop, padLeft = node.padLeft;
        for (int b = 0; b < B; b++) {
          for (int ho = 0; ho < Ho; ho++) {
            for (int wo = 0; wo < Wo; wo++) {
              float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * C;
              for (int c = 0; c < C; c++) dst[c] = -1e30f;
              for (int y = 0; y < node.kh; y++) {
                const int hi = ho * node.sh + y - padTop;
                if (hi < 0 || hi >= H) continue;
                for (int x = 0; x < node.kw; x++) {
                  const int wi = wo * node.sw + x - padLeft;
                  if (wi < 0 || wi >= W) continue;
                  const float* sPtr = vIn0 + ((b * H + hi) * W + wi) * C;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                  if (hasAvx2Fma) maxPoolRowAvx2(dst, sPtr, C);
                  else for (int c = 0; c < C; c++) if (sPtr[c] > dst[c]) dst[c] = sPtr[c];
#else
                  for (int c = 0; c < C; c++) if (sPtr[c] > dst[c]) dst[c] = sPtr[c];
#endif
                }
              }
              for (int c = 0; c < C; c++) dst[c] = applyAct(dst[c] < -1e29f ? 0.0f : dst[c], node.act, tOut0);
            }
          }
        }
        break;
      }
      case OpKind::AVERAGE_POOL_2D: {
        const int B = node.B, H = node.H, W = node.W, C = node.Cin;
        const int Ho = node.Ho, Wo = node.Wo, padTop = node.padTop, padLeft = node.padLeft;
        for (int b = 0; b < B; b++) {
          for (int ho = 0; ho < Ho; ho++) {
            for (int wo = 0; wo < Wo; wo++) {
              float* dst = vOut0 + ((b * Ho + ho) * Wo + wo) * C;
              std::fill(dst, dst + C, 0.0f);
              int cnt = 0;
              for (int y = 0; y < node.kh; y++) {
                const int hi = ho * node.sh + y - padTop;
                if (hi < 0 || hi >= H) continue;
                for (int x = 0; x < node.kw; x++) {
                  const int wi = wo * node.sw + x - padLeft;
                  if (wi < 0 || wi >= W) continue;
                  const float* sPtr = vIn0 + ((b * H + hi) * W + wi) * C;
                  for (int c = 0; c < C; c++) dst[c] += sPtr[c];
                  cnt++;
                }
              }
              const float inv = cnt > 0 ? 1.0f / cnt : 0.0f;
              for (int c = 0; c < C; c++) dst[c] = applyAct(dst[c] * inv, node.act, tOut0);
            }
          }
        }
        break;
      }
      case OpKind::MEAN: {
        if (tIn0->shape.size() == 4) {
          const int B = node.B, H = node.H, W = node.W, C = node.Cin;
          const float inv = 1.0f / static_cast<float>(H * W);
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
        break;
      }
      case OpKind::ADD: {
        const size_t n1 = m.workspace[node.inputs[1]].size();
        if (n1 == outN && !node.doRelu && !node.doRelu6) {
          for (size_t i = 0; i < outN; i++) vOut0[i] = vIn0[i] + vIn1[i];
        } else if (n1 == outN) {
          for (size_t i = 0; i < outN; i++) vOut0[i] = applyAct(vIn0[i] + vIn1[i], node.act, tOut0);
        } else {
          for (size_t i = 0; i < outN; i++) vOut0[i] = applyAct(vIn0[i] + vIn1[i % n1], node.act, tOut0);
        }
        break;
      }
      case OpKind::MUL: {
        const size_t n1 = m.workspace[node.inputs[1]].size();
        if (n1 == outN && !node.doRelu && !node.doRelu6) {
          for (size_t i = 0; i < outN; i++) vOut0[i] = vIn0[i] * vIn1[i];
        } else {
          for (size_t i = 0; i < outN; i++) vOut0[i] = applyAct(vIn0[i] * vIn1[i % n1], node.act, tOut0);
        }
        break;
      }
      case OpKind::CONCATENATION: {
        size_t off = 0;
        for (int32_t inIdx : node.inputs) {
          if (inIdx < 0) continue;
          const auto& src = m.workspace[inIdx];
          std::memcpy(vOut0 + off, src.data(), src.size() * sizeof(float));
          off += src.size();
        }
        break;
      }
      case OpKind::FULLY_CONNECTED: {
        const int Out = node.Cout, In = node.Cin;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (hasAvx2Fma) fcAvx2(vIn0, vIn1, vIn2, vOut0, In, Out, node.act, tOut0);
        else convDotScalar(vIn0, vIn1, vIn2, vOut0, In, Out, node.act, tOut0);
#else
        convDotScalar(vIn0, vIn1, vIn2, vOut0, In, Out, node.act, tOut0);
#endif
        break;
      }
      case OpKind::SOFTMAX: {
        float mx = vIn0[0];
        for (size_t i = 1; i < outN; i++) if (vIn0[i] > mx) mx = vIn0[i];
        float sum = 0.0f;
        for (size_t i = 0; i < outN; i++) {
          float e = std::exp((vIn0[i] - mx) * node.beta);
          vOut0[i] = e;
          sum += e;
        }
        const float inv = 1.0f / sum;
        for (size_t i = 0; i < outN; i++) vOut0[i] *= inv;
        break;
      }
      case OpKind::LSTM: {
        const int H = static_cast<int>(m.workspace[node.inputs[1]].size());
        const int In = static_cast<int>(m.workspace[node.inputs[0]].size());
        const int stride = In + H;
        const float* hPrev = vIn1;
        const float* wt = vIn2;
        const float* bias = m.workspace[node.inputs[3]].data();
        const float* cPrev = m.workspace[node.inputs[4]].data();
        float* hOut = m.workspace[node.outputs[0]].data();
        float* cOut = m.workspace[node.outputs[1]].data();
        acc.resize(4 * H);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (hasAvx2Fma) {
          lstmMatVecAvx2(vIn0, hPrev, wt, bias, acc.data(), In, H);
        } else {
          for (int g = 0; g < 4 * H; g++) {
            float s = bias[g];
            const float* row = wt + g * stride;
            for (int i = 0; i < In; i++) s += vIn0[i] * row[i];
            for (int j = 0; j < H; j++) s += hPrev[j] * row[In + j];
            acc[g] = s;
          }
        }
#else
        for (int g = 0; g < 4 * H; g++) {
          float s = bias[g];
          const float* row = wt + g * stride;
          for (int i = 0; i < In; i++) s += vIn0[i] * row[i];
          for (int j = 0; j < H; j++) s += hPrev[j] * row[In + j];
          acc[g] = s;
        }
#endif
        for (int k = 0; k < H; k++) {
          const float iG = 1.0f / (1.0f + std::exp(-acc[k]));
          const float jG = std::tanh(acc[H + k]);
          const float fG = 1.0f / (1.0f + std::exp(-acc[2 * H + k]));
          const float oG = 1.0f / (1.0f + std::exp(-acc[3 * H + k]));
          const float c = fG * cPrev[k] + iG * jG;
          cOut[k] = c;
          hOut[k] = oG * std::tanh(c);
        }
        break;
      }
      case OpKind::CUSTOM_BINCOUNT: {
        std::fill(vOut0, vOut0 + outN, 0.0f);
        const size_t n = m.workspace[node.inputs[0]].size();
        for (size_t i = 0; i < n; i++) {
          int idx = static_cast<int>(std::llround(vIn0[i]));
          if (idx >= 0 && static_cast<size_t>(idx) < outN) {
            float w = (vIn2 && i < m.workspace[node.inputs[2]].size()) ? vIn2[i] : 1.0f;
            vOut0[idx] += w;
          }
        }
        break;
      }
      case OpKind::CUSTOM_UNSORTED_SEG_SUM: {
        std::fill(vOut0, vOut0 + outN, 0.0f);
        const auto& segIds = m.workspace[node.inputs[1]];
        const size_t numSegs = segIds.size();
        const size_t inner = numSegs > 0 ? m.workspace[node.inputs[0]].size() / numSegs : 1;
        for (size_t i = 0; i < numSegs; i++) {
          int seg = static_cast<int>(std::llround(segIds[i]));
          if (seg >= 0 && (static_cast<size_t>(seg) + 1) * inner <= outN) {
            for (size_t j = 0; j < inner; j++) vOut0[seg * inner + j] += vIn0[i * inner + j];
          }
        }
        break;
      }
      case OpKind::CUSTOM_NGRAM_HASH: {
        std::fill(vOut0, vOut0 + outN, 0.0f);
        const size_t n = m.workspace[node.inputs[0]].size();
        for (size_t i = 0; i < std::min(n, outN); i++) {
          uint32_t h = static_cast<uint32_t>(std::llround(vIn0[i])) * 2654435761u;
          vOut0[i] = static_cast<float>(h % 65536u);
        }
        break;
      }
      case OpKind::CUSTOM_KMEANS_LOOKUP: {
        std::fill(vOut0, vOut0 + outN, 0.0f);
        if (vIn1 && !m.workspace[node.inputs[1]].empty()) {
          const size_t tableN = m.workspace[node.inputs[1]].size();
          const size_t nIds = m.workspace[node.inputs[0]].size();
          const size_t dim = nIds > 0 ? outN / nIds : outN;
          for (size_t i = 0; i < nIds; i++) {
            size_t idx = static_cast<size_t>(std::max(0LL, std::llround(vIn0[i])));
            if ((idx + 1) * dim <= tableN) {
              std::memcpy(vOut0 + i * dim, vIn1 + idx * dim, dim * sizeof(float));
            }
          }
        }
        break;
      }
      default:
        break;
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

napi_value NapiRunModelSingle(napi_env env, napi_callback_info info) {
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
  if (!mPtr || mPtr->inputs.empty() || mPtr->outputs.empty()) {
    napi_throw_error(env, nullptr, "Unknown or invalid model id");
    return nullptr;
  }
  TFLiteModel& m = *mPtr;

  void* data = nullptr;
  size_t blen = 0;
  napi_typedarray_type ttype;
  napi_get_typedarray_info(env, args[1], &ttype, &blen, &data, nullptr, nullptr);
  int32_t inIdx = m.inputs[0];
  if (ttype == napi_float32_array && inIdx >= 0 && static_cast<size_t>(inIdx) < m.workspace.size()) {
    size_t cp = std::min(blen, m.workspace[inIdx].size());
    std::memcpy(m.workspace[inIdx].data(), data, cp * sizeof(float));
  }

  executeModel(m);

  const auto& vec = m.workspace[m.outputs[0]];
  napi_value ab, ta;
  void* abData = nullptr;
  napi_create_arraybuffer(env, vec.size() * sizeof(float), &abData, &ab);
  std::memcpy(abData, vec.data(), vec.size() * sizeof(float));
  napi_create_typedarray(env, napi_float32_array, vec.size(), ab, 0, &ta);
  return ta;
}

napi_value NapiRunCtcWindow(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  uint32_t convId = 0, lstmId = 0;
  int32_t startT = 0, endT = 28;
  napi_get_value_uint32(env, args[0], &convId);
  napi_get_value_uint32(env, args[1], &lstmId);
  napi_get_value_int32(env, args[3], &startT);
  napi_get_value_int32(env, args[4], &endT);

  std::shared_ptr<TFLiteModel> convPtr, lstmPtr;
  {
    std::lock_guard<std::mutex> lock(g_modelsMutex);
    auto ic = g_models.find(convId);
    auto il = g_models.find(lstmId);
    if (ic != g_models.end()) convPtr = ic->second;
    if (il != g_models.end()) lstmPtr = il->second;
  }
  if (!convPtr || !lstmPtr || lstmPtr->inputs.size() < 5 || lstmPtr->outputs.size() < 5) {
    napi_throw_error(env, nullptr, "Invalid conv/lstm model ids for runCtcWindow");
    return nullptr;
  }

  TFLiteModel& mConv = *convPtr;
  TFLiteModel& mLstm = *lstmPtr;

  void* data = nullptr;
  size_t blen = 0;
  napi_typedarray_type ttype;
  napi_get_typedarray_info(env, args[2], &ttype, &blen, &data, nullptr, nullptr);
  int32_t convInIdx = mConv.inputs[0];
  if (ttype == napi_float32_array && convInIdx >= 0 && static_cast<size_t>(convInIdx) < mConv.workspace.size()) {
    size_t cp = std::min(blen, mConv.workspace[convInIdx].size());
    std::memcpy(mConv.workspace[convInIdx].data(), data, cp * sizeof(float));
  }

  executeModel(mConv);

  const auto& convOut = mConv.workspace[mConv.outputs[0]];
  auto& lstmIn0 = mLstm.workspace[mLstm.inputs[0]];
  const size_t featDim = lstmIn0.size();
  const size_t maxSteps = featDim > 0 ? convOut.size() / featDim : 0;
  const int32_t steps = std::min<int32_t>(endT, static_cast<int32_t>(maxSteps));

  // Zero recurrent state buffers (c0, h0, c1, h1)
  for (int s = 1; s < 5; s++) {
    auto& st = mLstm.workspace[mLstm.inputs[s]];
    std::fill(st.begin(), st.end(), 0.0f);
  }

  const size_t outCount = steps > 0 ? static_cast<size_t>(steps) : 0;
  napi_value abIdx, taIdx, abProb, taProb, res;
  void* pIdx = nullptr;
  void* pProb = nullptr;
  napi_create_arraybuffer(env, outCount * sizeof(int32_t), &pIdx, &abIdx);
  napi_create_arraybuffer(env, outCount * sizeof(float), &pProb, &abProb);
  int32_t* outIdxArr = static_cast<int32_t*>(pIdx);
  float* outProbArr = static_cast<float*>(pProb);

  constexpr float INV_3 = 1.0f / 3.0f;
  for (int32_t t = 0; t < steps; t++) {
    const float* feat = convOut.data() + static_cast<size_t>(t) * featDim;
    float* dstIn = lstmIn0.data();
    for (size_t i = 0; i < featDim; i++) {
      dstIn[i] = feat[i] * INV_3 - 1.0f;
    }

    executeModel(mLstm);

    const auto& probs = mLstm.workspace[mLstm.outputs[0]];
    int32_t bestIdx = 0;
    float bestP = -1.0f;
    const size_t pLen = probs.size();
    for (size_t k = 0; k < pLen; k++) {
      if (probs[k] > bestP) {
        bestP = probs[k];
        bestIdx = static_cast<int32_t>(k);
      }
    }
    outIdxArr[t] = bestIdx;
    outProbArr[t] = bestP;

    // Feed recurrent outputs [1..4] back into inputs [1..4] in-place
    if (t + 1 < steps) {
      for (int s = 1; s < 5; s++) {
        const auto& srcS = mLstm.workspace[mLstm.outputs[s]];
        auto& dstS = mLstm.workspace[mLstm.inputs[s]];
        std::memcpy(dstS.data(), srcS.data(), std::min(srcS.size(), dstS.size()) * sizeof(float));
      }
    }
  }

  napi_create_typedarray(env, napi_int32_array, outCount, abIdx, 0, &taIdx);
  napi_create_typedarray(env, napi_float32_array, outCount, abProb, 0, &taProb);
  napi_create_object(env, &res);
  napi_set_named_property(env, res, "indices", taIdx);
  napi_set_named_property(env, res, "probs", taProb);
  return res;
}

napi_value NapiFreeModel(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  uint32_t id = 0;
  napi_get_value_uint32(env, args[0], &id);
  bool erased = false;
  {
    std::lock_guard<std::mutex> lock(g_modelsMutex);
    erased = g_models.erase(id) > 0;
  }
  napi_value res;
  napi_get_boolean(env, erased, &res);
  return res;
}

napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    {"loadModel", nullptr, NapiLoadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"freeModel", nullptr, NapiFreeModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runModel", nullptr, NapiRunModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runModelSingle", nullptr, NapiRunModelSingle, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runCtcWindow", nullptr, NapiRunCtcWindow, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"decodeImage", nullptr, NapiDecodeImage, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, 6, desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)

} // namespace
