// The body of attention_long.comp and attention_long_f16.comp, which define
// the cache's types and readers as attention.comp does (attention.glsl).

// attention.glsl for tokens that see more than its MAX_KEYS keys: a
// workgroup per (head, token) walks the keys in tiles of TILE, scores each
// tile as attention.glsl does, and folds it into a running largest score,
// sum of exponentials and weighted sum of values (an online softmax),
// rescaling what came before whenever the largest score grows. An
// invocation keeps the running sums of up to DIMS dimensions, so head_dim
// may be at most DIMS * 128. It sums in another order than attention.glsl,
// so the host uses it only past MAX_KEYS keys.
const uint TILE = 2048;
const uint DIMS = 4;

layout(local_size_x = 128) in;
layout(push_constant) uniform Params {
  Vec4s q;
  KEYS keys;
  VALUES values;
  Floats gate;
  Floats out_;
  uint position;
  uint window;
  uint heads;
  uint hd;
  uint kv_dim;
  uint group;
  float scale;
  uint gated;
  uint full;
} p;

shared float scores[TILE];
shared float partial[64];

void main() {
  const uint head = gl_WorkGroupID.x, token = gl_WorkGroupID.y;
  const uint tid = gl_LocalInvocationID.x, threads = gl_WorkGroupSize.x;
  const uint pos = p.position + token;
  const uint start =
      p.full != 0u ? 0u : (p.window > 0u && pos >= p.window ? pos - p.window + 1u : 0u);
  const uint count = p.full != 0u ? p.position : (pos - start + 1u);
  const uint qo = (token * p.heads + head) * p.hd;
  const uint kvo = head / p.group * p.hd;
  const uint hd4 = p.hd / 4;
  float m = -1.0 / 0.0;
  precise float sum = 0.0;
  precise float acc[DIMS];
  for (uint k = 0; k < DIMS; k++) acc[k] = 0.0;
  for (uint lo = 0; lo < count; lo += TILE) {
    const uint here = min(TILE, count - lo);
    // The previous tile is done with the scores and with partial.
    barrier();
    for (uint i = gl_SubgroupID; i < here; i += gl_NumSubgroups) {
      const uint ko = ((start + lo + i) * p.kv_dim + kvo) / 4;
      precise float d = 0.0;
      for (uint c = gl_SubgroupInvocationID; c < hd4; c += gl_SubgroupSize) {
        d += dot(p.q.v[qo / 4 + c], KEY4(ko + c));
      }
      d = subgroupAdd(d);
      if (subgroupElect()) scores[i] = d * p.scale;
    }
    barrier();
    float tm = -1.0 / 0.0;
    for (uint i = tid; i < here; i += threads) tm = max(tm, scores[i]);
    tm = subgroupMax(tm);
    if (subgroupElect()) partial[gl_SubgroupID] = tm;
    barrier();
    tm = partial[0];
    for (uint s = 1; s < gl_NumSubgroups; s++) tm = max(tm, partial[s]);
    const float mn = max(m, tm);
    const float rescale = lo == 0u ? 0.0 : exp(m - mn);
    precise float ts = 0.0;
    for (uint i = tid; i < here; i += threads) {
      const float e = exp(scores[i] - mn);
      scores[i] = e;
      ts += e;
    }
    ts = subgroupAdd(ts);
    barrier();
    if (subgroupElect()) partial[gl_SubgroupID] = ts;
    barrier();
    ts = 0.0;
    for (uint s = 0; s < gl_NumSubgroups; s++) ts += partial[s];
    sum = sum * rescale + ts;
    m = mn;
    for (uint k = 0; k < DIMS; k++) {
      const uint d = tid + k * threads;
      if (d >= p.hd) break;
      precise float a = 0.0;
      for (uint i = 0; i < here; i++) {
        a += scores[i] * VALUE((start + lo + i) * p.kv_dim + kvo + d);
      }
      acc[k] = acc[k] * rescale + a;
    }
  }
  const float g = p.gated != 0u ? 1.0 / (1.0 + exp(-p.gate.v[token * p.heads + head])) : 1.0;
  for (uint k = 0; k < DIMS; k++) {
    const uint d = tid + k * threads;
    if (d >= p.hd) break;
    p.out_.v[qo + d] = p.gated != 0u ? (acc[k] / sum) * g : acc[k] / sum;
  }
}
