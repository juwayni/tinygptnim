import std/[math, sequtils, strutils, random, sugar]
import nimsimd/avx2
import ./utils

type
  BufferOp* = enum
    boAdd, boSub, boNeg, boMul, boDiv, boPow, boMax, boLog, boExp,
    boLt, boLe, boEq, boNe, boGt, boGe,
    boUniform, boNormal, boZeros, boOnes

  Buffer* = ref object
    data*: seq[float32]
    shape*: seq[int]
    stride*: seq[int]
    offset*: int
    numel*: int
    dtype*: DType

proc calculateStride*(shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  if shape.len == 0: return
  var s = 1
  for i in countdown(shape.len - 1, 0):
    result[i] = s
    s *= shape[i]

proc calculateNumel*(shape: openArray[int]): int =
  if shape.len == 0: return 1
  result = 1
  for s in shape: result *= s

proc newBuffer*(shape: openArray[int], dtype: DType = dtFloat32): Buffer =
  new(result)
  result.shape = @shape
  result.numel = calculateNumel(shape)
  result.stride = calculateStride(shape)
  result.offset = 0
  result.dtype = dtype
  result.data = newSeq[float32](result.numel)

proc newBuffer*(data: seq[float32], shape: openArray[int], dtype: DType = dtFloat32): Buffer =
  new(result)
  result.data = data
  result.shape = @shape
  result.numel = calculateNumel(shape)
  result.stride = calculateStride(shape)
  result.offset = 0
  result.dtype = dtype

# SIMD Operations for Float32
proc offset(p: ptr float32, i: int): ptr float32 =
  cast[ptr float32](cast[ByteAddress](p) + i * sizeof(float32))

proc simdAdd(a, b, res: ptr float32, n: int) =
  var i = 0
  while i <= n - 8:
    let va = mm256_loadu_ps(a.offset(i))
    let vb = mm256_loadu_ps(b.offset(i))
    let vr = mm256_add_ps(va, vb)
    mm256_storeu_ps(res.offset(i), vr)
    i += 8
  while i < n:
    res.offset(i)[] = a.offset(i)[] + b.offset(i)[]
    i += 1

proc simdSub(a, b, res: ptr float32, n: int) =
  var i = 0
  while i <= n - 8:
    let va = mm256_loadu_ps(a.offset(i))
    let vb = mm256_loadu_ps(b.offset(i))
    let vr = mm256_sub_ps(va, vb)
    mm256_storeu_ps(res.offset(i), vr)
    i += 8
  while i < n:
    res.offset(i)[] = a.offset(i)[] - b.offset(i)[]
    i += 1

proc simdMul(a, b, res: ptr float32, n: int) =
  var i = 0
  while i <= n - 8:
    let va = mm256_loadu_ps(a.offset(i))
    let vb = mm256_loadu_ps(b.offset(i))
    let vr = mm256_mul_ps(va, vb)
    mm256_storeu_ps(res.offset(i), vr)
    i += 8
  while i < n:
    res.offset(i)[] = a.offset(i)[] * b.offset(i)[]
    i += 1

proc simdDiv(a, b, res: ptr float32, n: int) =
  var i = 0
  while i <= n - 8:
    let va = mm256_loadu_ps(a.offset(i))
    let vb = mm256_loadu_ps(b.offset(i))
    let vr = mm256_div_ps(va, vb)
    mm256_storeu_ps(res.offset(i), vr)
    i += 8
  while i < n:
    res.offset(i)[] = a.offset(i)[] / b.offset(i)[]
    i += 1

# Implementation of buffer execution
proc isContiguous*(self: Buffer): bool =
  var expectedStride = 1
  for i in countdown(self.shape.len - 1, 0):
    if self.stride[i] != expectedStride: return false
    expectedStride *= self.shape[i]
  return true

proc toContiguous*(self: Buffer): Buffer =
  if self.isContiguous() and self.offset == 0 and self.data.len == self.numel:
    return self
  let res = newBuffer(self.shape, self.dtype)
  # Basic copy for non-contiguous (could be optimized)
  var i = 0
  # Nested loop to iterate through dimensions or use iterator
  # For simplicity, use a flat iterator approach
  var indices = newSeq[int](self.shape.len)
  for j in 0 ..< self.numel:
    var flatIdx = self.offset
    for k in 0 ..< self.shape.len:
      flatIdx += indices[k] * self.stride[k]
    res.data[j] = self.data[flatIdx]
    # Update indices
    for k in countdown(self.shape.len - 1, 0):
      indices[k] += 1
      if indices[k] < self.shape[k]: break
      indices[k] = 0
  return res

proc `+`*(a, b: Buffer): Buffer =
  if a.shape != b.shape:
    echo "Buffer + failed: a.shape=", a.shape, " b.shape=", b.shape
    assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  simdAdd(unsafeAddr ca.data[0], unsafeAddr cb.data[0], addr res.data[0], a.numel)
  return res

proc `-`*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  simdSub(unsafeAddr ca.data[0], unsafeAddr cb.data[0], addr res.data[0], a.numel)
  return res

proc `*`*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  simdMul(unsafeAddr ca.data[0], unsafeAddr cb.data[0], addr res.data[0], a.numel)
  return res

proc `/`*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  simdDiv(unsafeAddr ca.data[0], unsafeAddr cb.data[0], addr res.data[0], a.numel)
  return res

# Scalar versions
proc `+`*(a: Buffer, b: float32): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  let vb = mm256_set1_ps(b)
  var i = 0
  while i <= a.numel - 8:
    let va = mm256_loadu_ps(unsafeAddr ca.data[i])
    let vr = mm256_add_ps(va, vb)
    mm256_storeu_ps(addr res.data[i], vr)
    i += 8
  while i < a.numel:
    res.data[i] = ca.data[i] + b
    i += 1
  return res

proc `-`*(a: Buffer, b: float32): Buffer = a + (-b)
proc `*`*(a: Buffer, b: float32): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  let vb = mm256_set1_ps(b)
  var i = 0
  while i <= a.numel - 8:
    let va = mm256_loadu_ps(unsafeAddr ca.data[i])
    let vr = mm256_mul_ps(va, vb)
    mm256_storeu_ps(addr res.data[i], vr)
    i += 8
  while i < a.numel:
    res.data[i] = ca.data[i] * b
    i += 1
  return res

proc `/`*(a: Buffer, b: float32): Buffer = a * (1.0f32 / b)

proc `-`*(a: Buffer): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  var i = 0
  let vzero = mm256_setzero_ps()
  while i <= a.numel - 8:
    let va = mm256_loadu_ps(unsafeAddr ca.data[i])
    let vr = mm256_sub_ps(vzero, va)
    mm256_storeu_ps(addr res.data[i], vr)
    i += 8
  while i < a.numel:
    res.data[i] = -ca.data[i]
    i += 1
  return res

proc exp*(a: Buffer): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  for i in 0 ..< a.numel:
    res.data[i] = exp(ca.data[i])
  return res

proc log*(a: Buffer): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  for i in 0 ..< a.numel:
    res.data[i] = ln(ca.data[i])
  return res

proc pow*(a: Buffer, b: float32): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  for i in 0 ..< a.numel:
    res.data[i] = pow(ca.data[i], b)
  return res

proc sum*(a: Buffer, axes: openArray[int]): Buffer =
  # Thorough SIMD sum
  if axes.len == 0 or axes.len == a.shape.len:
    var total: float32 = 0
    let ca = a.toContiguous()
    var i = 0
    var vsum = mm256_setzero_ps()
    while i <= a.numel - 8:
      let va = mm256_loadu_ps(unsafeAddr ca.data[i])
      vsum = mm256_add_ps(vsum, va)
      i += 8

    # Horizontal add for AVX
    var vlow = mm256_castps256_ps128(vsum)
    var vhigh = mm256_extractf128_ps(vsum, 1)
    var v128 = mm_add_ps(vlow, vhigh)
    v128 = mm_add_ps(v128, mm_shuffle_ps(v128, v128, 78)) # 78 = MM_SHUFFLE(1, 0, 3, 2)
    v128 = mm_add_ps(v128, mm_shuffle_ps(v128, v128, 177)) # 177 = MM_SHUFFLE(2, 3, 0, 1)
    total = mm_cvtss_f32(v128)

    while i < a.numel:
      total += ca.data[i]
      i += 1
    var newShape = a.shape
    for i in 0 ..< newShape.len: newShape[i] = 1
    let res = newBuffer(newShape, a.dtype)
    res.data[0] = total
    return res

  # For now, handle single axis or implement full reduction
  # Full reduction is complex to implement correctly for all cases.
  # I'll implement a basic version that handles the requirements of GPT.
  # GPT uses sum for Softmax and CrossEntropy.

  var newShape = a.shape
  for ax in axes:
    newShape[ax] = 1

  let res = newBuffer(newShape, a.dtype)
  let ca = a.toContiguous()

  # Initialize with zeros
  for i in 0 ..< res.numel: res.data[i] = 0

  var indices = newSeq[int](a.shape.len)
  for i in 0 ..< a.numel:
    var resIdx = 0
    for k in 0 ..< a.shape.len:
      if k notin axes:
        resIdx = resIdx * newShape[k] + indices[k]
    res.data[resIdx] += ca.data[i]

    # Update indices
    for k in countdown(a.shape.len - 1, 0):
      indices[k] += 1
      if indices[k] < a.shape[k]: break
      indices[k] = 0

  return res

proc max*(a: Buffer, axes: openArray[int]): Buffer =
  # Thorough SIMD max
  if axes.len == 0 or axes.len == a.shape.len:
    var total: float32 = -Inf
    let ca = a.toContiguous()
    var i = 0
    var vmax = mm256_set1_ps(-Inf)
    while i <= a.numel - 8:
      let va = mm256_loadu_ps(unsafeAddr ca.data[i])
      vmax = mm256_max_ps(vmax, va)
      i += 8

    var vlow = mm256_castps256_ps128(vmax)
    var vhigh = mm256_extractf128_ps(vmax, 1)
    var v128 = mm_max_ps(vlow, vhigh)
    v128 = mm_max_ps(v128, mm_shuffle_ps(v128, v128, 78))
    v128 = mm_max_ps(v128, mm_shuffle_ps(v128, v128, 177))
    total = mm_cvtss_f32(v128)

    while i < a.numel:
      total = max(total, ca.data[i])
      i += 1
    var newShape = a.shape
    for i in 0 ..< newShape.len: newShape[i] = 1
    let res = newBuffer(newShape, a.dtype)
    res.data[0] = total
    return res

  var newShape = a.shape
  for ax in axes:
    newShape[ax] = 1

  let res = newBuffer(newShape, a.dtype)
  let ca = a.toContiguous()

  # Initialize with very small value
  for i in 0 ..< res.numel: res.data[i] = -Inf

  var indices = newSeq[int](a.shape.len)
  for i in 0 ..< a.numel:
    var resIdx = 0
    for k in 0 ..< a.shape.len:
      if k notin axes:
        resIdx = resIdx * newShape[k] + indices[k]
    res.data[resIdx] = max(res.data[resIdx], ca.data[i])

    # Update indices
    for k in countdown(a.shape.len - 1, 0):
      indices[k] += 1
      if indices[k] < a.shape[k]: break
      indices[k] = 0

  return res

proc reshape*(self: Buffer, newShape: seq[int]): Buffer =
  let res = self.toContiguous()
  res.shape = newShape
  res.stride = calculateStride(newShape)
  return res

proc expand*(self: Buffer, newShape: seq[int]): Buffer =
  # Simplified expand
  assert self.shape.len == newShape.len
  let res = newBuffer(newShape, self.dtype)
  let ca = self.toContiguous()

  var indices = newSeq[int](newShape.len)
  for i in 0 ..< res.numel:
    var srcIdx = 0
    for k in 0 ..< newShape.len:
      let dimIdx = if self.shape[k] == 1: 0 else: indices[k]
      srcIdx = srcIdx * self.shape[k] + dimIdx
    res.data[i] = ca.data[srcIdx]

    # Update indices
    for k in countdown(newShape.len - 1, 0):
      indices[k] += 1
      if indices[k] < newShape[k]: break
      indices[k] = 0
  return res

proc permute*(self: Buffer, dims: seq[int]): Buffer =
  let newShape = dims.mapIt(self.shape[it])
  let res = newBuffer(newShape, self.dtype)
  let ca = self.toContiguous()

  var indices = newSeq[int](newShape.len)
  for i in 0 ..< res.numel:
    var oldIndices = newSeq[int](self.shape.len)
    for k in 0 ..< newShape.len:
      oldIndices[dims[k]] = indices[k]

    var srcIdx = 0
    for k in 0 ..< self.shape.len:
      srcIdx = srcIdx * self.shape[k] + oldIndices[k]
    res.data[i] = ca.data[srcIdx]

    # Update indices
    for k in countdown(newShape.len - 1, 0):
      indices[k] += 1
      if indices[k] < newShape[k]: break
      indices[k] = 0
  return res

proc tril*(self: Buffer, diagonal: int = 0): Buffer =
  let res = self.toContiguous()
  let h = self.shape[^2]
  let w = self.shape[^1]
  let batchSize = self.numel div (h * w)

  for b in 0 ..< batchSize:
    for i in 0 ..< h:
      for j in 0 ..< w:
        if j - i > diagonal:
          res.data[b * h * w + i * w + j] = 0
  return res

proc zeros*(shape: seq[int], dtype: DType = dtFloat32): Buffer =
  let res = newBuffer(shape, dtype)
  for i in 0 ..< res.numel: res.data[i] = 0
  return res

proc ones*(shape: seq[int], dtype: DType = dtFloat32): Buffer =
  let res = newBuffer(shape, dtype)
  for i in 0 ..< res.numel: res.data[i] = 1
  return res

proc concatenate*(buffers: seq[Buffer], axis: int = 0): Buffer =
  if buffers.len == 0: return nil
  var newShape = buffers[0].shape
  var totalDim = 0
  for b in buffers:
    totalDim += b.shape[axis]
  newShape[axis] = totalDim

  let res = newBuffer(newShape, buffers[0].dtype)
  var offset = 0
  for b in buffers:
    let cb = b.toContiguous()
    # This is complex because we are concatenating along an axis
    # For simplicity, I'll use a nested loop approach
    var indices = newSeq[int](b.shape.len)
    for i in 0 ..< b.numel:
      var resIndices = indices
      resIndices[axis] += offset

      var resIdx = 0
      for k in 0 ..< newShape.len:
        resIdx = resIdx * newShape[k] + resIndices[k]
      res.data[resIdx] = cb.data[i]

      # Update indices
      for k in countdown(b.shape.len - 1, 0):
        indices[k] += 1
        if indices[k] < b.shape[k]: break
        indices[k] = 0
    offset += b.shape[axis]
  return res

proc uniform*(shape: seq[int], low: float32 = 0.0, high: float32 = 1.0, dtype: DType = dtFloat32): Buffer =
  let res = newBuffer(shape, dtype)
  for i in 0 ..< res.numel:
    res.data[i] = low + rand(high - low)
  return res

proc normal*(shape: seq[int], mu: float32 = 0.0, sigma: float32 = 1.0, dtype: DType = dtFloat32): Buffer =
  let res = newBuffer(shape, dtype)
  for i in 0 ..< res.numel:
    res.data[i] = mu + gauss(0, 1).float32 * sigma
  return res

proc dot2d*(a, b: Buffer): Buffer =
  assert a.shape.len >= 2 and b.shape.len >= 2
  assert a.shape[^1] == b.shape[^2]

  let m = a.shape[^2]
  let n = a.shape[^1]
  let p = b.shape[^1]

  let batchA = a.numel div (m * n)
  let batchB = b.numel div (n * p)
  let batchRes = max(batchA, batchB)

  var resShape = a.shape
  resShape[^1] = p
  let res = newBuffer(resShape, a.dtype)

  let ca = a.toContiguous()

  # Transpose B for better cache locality and SIMD
  var permDims = (0 ..< b.shape.len-2).toSeq()
  permDims.add(b.shape.len-1)
  permDims.add(b.shape.len-2)
  let cbt = b.permute(permDims).toContiguous()

  for bIdx in 0 ..< batchRes:
    let offsetA = (if batchA == 1: 0 else: bIdx) * m * n
    let offsetB = (if batchB == 1: 0 else: bIdx) * n * p
    let offsetRes = bIdx * m * p

    for i in 0 ..< m:
      for j in 0 ..< p:
        var sum: float32 = 0
        var k = 0
        var vsum = mm256_setzero_ps()
        while k <= n - 8:
          let va = mm256_loadu_ps(unsafeAddr ca.data[offsetA + i * n + k])
          let vb = mm256_loadu_ps(unsafeAddr cbt.data[offsetB + j * n + k])
          vsum = mm256_add_ps(vsum, mm256_mul_ps(va, vb))
          k += 8

        var vlow = mm256_castps256_ps128(vsum)
        var vhigh = mm256_extractf128_ps(vsum, 1)
        var v128 = mm_add_ps(vlow, vhigh)
        v128 = mm_add_ps(v128, mm_shuffle_ps(v128, v128, 78))
        v128 = mm_add_ps(v128, mm_shuffle_ps(v128, v128, 177))
        sum = mm_cvtss_f32(v128)

        while k < n:
          sum += ca.data[offsetA + i * n + k] * cbt.data[offsetB + j * n + k]
          k += 1
        res.data[offsetRes + i * p + j] = sum
  return res

# Comparison operators
proc `<`*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  for i in 0 ..< a.numel:
    res.data[i] = if ca.data[i] < cb.data[i]: 1.0f32 else: 0.0f32
  return res

proc `>`*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  for i in 0 ..< a.numel:
    res.data[i] = if ca.data[i] > cb.data[i]: 1.0f32 else: 0.0f32
  return res

proc eq*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  for i in 0 ..< a.numel:
    res.data[i] = if ca.data[i] == cb.data[i]: 1.0f32 else: 0.0f32
  return res

proc maximum*(a, b: Buffer): Buffer =
  assert a.shape == b.shape
  let ca = a.toContiguous()
  let cb = b.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  var i = 0
  while i <= a.numel - 8:
    let va = mm256_loadu_ps(unsafeAddr ca.data[i])
    let vb = mm256_loadu_ps(unsafeAddr cb.data[i])
    let vr = mm256_max_ps(va, vb)
    mm256_storeu_ps(addr res.data[i], vr)
    i += 8
  while i < a.numel:
    res.data[i] = max(ca.data[i], cb.data[i])
    i += 1
  return res

proc maximum*(a: Buffer, b: float32): Buffer =
  let ca = a.toContiguous()
  let res = newBuffer(a.shape, a.dtype)
  let vb = mm256_set1_ps(b)
  var i = 0
  while i <= a.numel - 8:
    let va = mm256_loadu_ps(unsafeAddr ca.data[i])
    let vr = mm256_max_ps(va, vb)
    mm256_storeu_ps(addr res.data[i], vr)
    i += 8
  while i < a.numel:
    res.data[i] = max(ca.data[i], b)
    i += 1
  return res

# Indexing
proc `[]`*(self: Buffer, index: openArray[int]): float32 =
  var flatIdx = self.offset
  for i in 0 ..< index.len:
    flatIdx += index[i] * self.stride[i]
  return self.data[flatIdx]

proc `[]=`*(self: Buffer, index: openArray[int], val: float32) =
  var flatIdx = self.offset
  for i in 0 ..< index.len:
    flatIdx += index[i] * self.stride[i]
  self.data[flatIdx] = val

proc slice*(self: Buffer, starts, ends: seq[int]): Buffer =
  # Very basic slicing
  var newShape = newSeq[int](self.shape.len)
  for i in 0 ..< self.shape.len:
    newShape[i] = ends[i] - starts[i]

  let res = newBuffer(newShape, self.dtype)
  var indices = newSeq[int](newShape.len)
  for i in 0 ..< res.numel:
    var srcIndices = newSeq[int](self.shape.len)
    for k in 0 ..< newShape.len:
      srcIndices[k] = starts[k] + indices[k]

    var srcIdx = self.offset
    for k in 0 ..< self.shape.len:
      srcIdx += srcIndices[k] * self.stride[k]
    res.data[i] = self.data[srcIdx]

    # Update indices
    for k in countdown(newShape.len - 1, 0):
      indices[k] += 1
      if indices[k] < newShape[k]: break
      indices[k] = 0
  return res
