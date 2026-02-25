import ./buffer
import ./utils
import std/sequtils

type
  Operation* = ref object of RootObj
    needsInputGrad*: seq[bool]

method forward*(self: Operation, args: seq[Buffer]): Buffer {.base.} =
  raise newException(CatchableError, "forward not implemented")

method backward*(self: Operation, incomingGrad: Buffer): seq[Buffer] {.base.} =
  raise newException(CatchableError, "backward not implemented")

# Add
type AddOp* = ref object of Operation
method forward*(self: AddOp, args: seq[Buffer]): Buffer =
  return args[0] + args[1]
method backward*(self: AddOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad else: nil
  let g2 = if self.needsInputGrad[1]: incomingGrad else: nil
  return @[g1, g2]

# Embedding
type EmbeddingOp* = ref object of Operation
  indices: Buffer
  inputShape: seq[int]
method forward*(self: EmbeddingOp, args: seq[Buffer]): Buffer =
  let embeddings = args[0]
  let indices = args[1]
  self.indices = indices
  self.inputShape = embeddings.shape
  let batchSize = indices.shape[0]
  let seqLen = indices.shape[1]
  let embDim = embeddings.shape[1]

  let res = newBuffer(@[batchSize, seqLen, embDim], embeddings.dtype)
  let embData = embeddings.toContiguous().data
  let idxData = indices.toContiguous().data

  for i in 0 ..< batchSize * seqLen:
    let idx = idxData[i].int
    for j in 0 ..< embDim:
      res.data[i * embDim + j] = embData[idx * embDim + j]
  return res

method backward*(self: EmbeddingOp, incomingGrad: Buffer): seq[Buffer] =
  var g1: Buffer = nil
  if self.needsInputGrad[0]:
    g1 = zeros(self.inputShape)
    let idxData = self.indices.toContiguous().data
    let gradData = incomingGrad.toContiguous().data
    let embDim = self.inputShape[1]
    for i in 0 ..< self.indices.numel:
      let idx = idxData[i].int
      for j in 0 ..< embDim:
        g1.data[idx * embDim + j] += gradData[i * embDim + j]
  return @[g1, cast[Buffer](nil)]

# Sub
type SubOp* = ref object of Operation
method forward*(self: SubOp, args: seq[Buffer]): Buffer =
  return args[0] - args[1]
method backward*(self: SubOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad else: nil
  let g2 = if self.needsInputGrad[1]: -incomingGrad else: nil
  return @[g1, g2]

# Neg
type NegOp* = ref object of Operation
method forward*(self: NegOp, args: seq[Buffer]): Buffer =
  return -args[0]
method backward*(self: NegOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: -incomingGrad else: nil
  return @[g1]

# Mul
type MulOp* = ref object of Operation
  firstBuffer, secondBuffer: Buffer
method forward*(self: MulOp, args: seq[Buffer]): Buffer =
  self.firstBuffer = args[0]
  self.secondBuffer = args[1]
  return args[0] * args[1]
method backward*(self: MulOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: self.secondBuffer * incomingGrad else: nil
  let g2 = if self.needsInputGrad[1]: self.firstBuffer * incomingGrad else: nil
  return @[g1, g2]

# Div
type DivOp* = ref object of Operation
  firstBuffer, secondBuffer: Buffer
method forward*(self: DivOp, args: seq[Buffer]): Buffer =
  self.firstBuffer = args[0]
  self.secondBuffer = args[1]
  return args[0] / args[1]
method backward*(self: DivOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad / self.secondBuffer else: nil
  var g2: Buffer = nil
  if self.needsInputGrad[1]:
    g2 = -(self.firstBuffer * incomingGrad) / (self.secondBuffer * self.secondBuffer)
  return @[g1, g2]

# Pow
type PowOp* = ref object of Operation
  buffer: Buffer
  exponent: float32
proc newPowOp*(exponent: float32): PowOp =
  new(result)
  result.exponent = exponent
method forward*(self: PowOp, args: seq[Buffer]): Buffer =
  self.buffer = args[0]
  return self.buffer.pow(self.exponent)
method backward*(self: PowOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: (self.buffer.pow(self.exponent - 1.0f32) * self.exponent) * incomingGrad else: nil
  return @[g1]

# Exp
type ExpOp* = ref object of Operation
  resultBuffer: Buffer
method forward*(self: ExpOp, args: seq[Buffer]): Buffer =
  self.resultBuffer = args[0].exp()
  return self.resultBuffer
method backward*(self: ExpOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: self.resultBuffer * incomingGrad else: nil
  return @[g1]

# Log
type LogOp* = ref object of Operation
  buffer: Buffer
method forward*(self: LogOp, args: seq[Buffer]): Buffer =
  self.buffer = args[0]
  return self.buffer.log()
method backward*(self: LogOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad / self.buffer else: nil
  return @[g1]

# Relu
type ReluOp* = ref object of Operation
  buffer: Buffer
method forward*(self: ReluOp, args: seq[Buffer]): Buffer =
  self.buffer = args[0]
  return self.buffer.maximum(0.0f32)
method backward*(self: ReluOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: (self.buffer > zeros(self.buffer.shape)) * incomingGrad else: nil
  return @[g1]

# Sum
type SumOp* = ref object of Operation
  inputShape: seq[int]
  axes: seq[int]
proc newSumOp*(axes: seq[int]): SumOp =
  new(result)
  result.axes = axes
method forward*(self: SumOp, args: seq[Buffer]): Buffer =
  self.inputShape = args[0].shape
  return args[0].sum(self.axes)
method backward*(self: SumOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad.expand(self.inputShape) else: nil
  return @[g1]

# Max
type MaxOp* = ref object of Operation
  buffer, resultBuffer: Buffer
  axes: seq[int]
proc newMaxOp*(axes: seq[int]): MaxOp =
  new(result)
  result.axes = axes
method forward*(self: MaxOp, args: seq[Buffer]): Buffer =
  self.buffer = args[0]
  self.resultBuffer = args[0].max(self.axes)
  return self.resultBuffer
method backward*(self: MaxOp, incomingGrad: Buffer): seq[Buffer] =
  if self.needsInputGrad[0]:
    let maxIs1s = ones(self.buffer.shape) - (self.buffer < self.resultBuffer.expand(self.buffer.shape))
    let divisor = maxIs1s.sum(self.axes).expand(self.buffer.shape)
    let g1 = (maxIs1s / divisor) * incomingGrad.expand(self.buffer.shape)
    return @[g1]
  else:
    return @[cast[Buffer](nil)]

# Reshape
type ReshapeOp* = ref object of Operation
  inputShape, newShape: seq[int]
proc newReshapeOp*(newShape: seq[int]): ReshapeOp =
  new(result)
  result.newShape = newShape
method forward*(self: ReshapeOp, args: seq[Buffer]): Buffer =
  self.inputShape = args[0].shape
  return args[0].reshape(self.newShape)
method backward*(self: ReshapeOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad.reshape(self.inputShape) else: nil
  return @[g1]

# Expand
type ExpandOp* = ref object of Operation
  inputShape, newShape: seq[int]
proc newExpandOp*(newShape: seq[int]): ExpandOp =
  new(result)
  result.newShape = newShape
method forward*(self: ExpandOp, args: seq[Buffer]): Buffer =
  self.inputShape = args[0].shape
  return args[0].expand(self.newShape)
method backward*(self: ExpandOp, incomingGrad: Buffer): seq[Buffer] =
  if self.needsInputGrad[0]:
    var axes: seq[int] = @[]
    for i in 0 ..< incomingGrad.shape.len:
      if self.inputShape[i] != incomingGrad.shape[i]:
        axes.add(i)
    return @[incomingGrad.sum(axes)]
  else:
    return @[cast[Buffer](nil)]

# Permute
type PermuteOp* = ref object of Operation
  inputOrder: seq[int]
proc newPermuteOp*(dims: seq[int]): PermuteOp =
  new(result)
  result.inputOrder = dims
method forward*(self: PermuteOp, args: seq[Buffer]): Buffer =
  return args[0].permute(self.inputOrder)
method backward*(self: PermuteOp, incomingGrad: Buffer): seq[Buffer] =
  if self.needsInputGrad[0]:
    let invOrder = argsort(self.inputOrder)
    return @[incomingGrad.permute(invOrder)]
  else:
    return @[cast[Buffer](nil)]

# Tril
type TrilOp* = ref object of Operation
  diagonal: int
proc newTrilOp*(diagonal: int = 0): TrilOp =
  new(result)
  result.diagonal = diagonal
method forward*(self: TrilOp, args: seq[Buffer]): Buffer =
  return args[0].tril(self.diagonal)
method backward*(self: TrilOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: incomingGrad.tril(self.diagonal) else: nil
  return @[g1]

# Maximum
type MaximumOp* = ref object of Operation
  firstBuffer, secondBuffer: Buffer
method forward*(self: MaximumOp, args: seq[Buffer]): Buffer =
  self.firstBuffer = args[0]
  self.secondBuffer = args[1]
  return args[0].maximum(args[1])
method backward*(self: MaximumOp, incomingGrad: Buffer): seq[Buffer] =
  let g1 = if self.needsInputGrad[0]: (self.firstBuffer > self.secondBuffer) * incomingGrad else: nil
  let g2 = if self.needsInputGrad[1]: (self.secondBuffer > self.firstBuffer) * incomingGrad else: nil
  return @[g1, g2]

# Concatenate
type ConcatenateOp* = ref object of Operation
  axis: int
  buffers: seq[Buffer]
proc newConcatenateOp*(axis: int): ConcatenateOp =
  new(result)
  result.axis = axis
method forward*(self: ConcatenateOp, args: seq[Buffer]): Buffer =
  self.buffers = args
  return concatenate(args, self.axis)
method backward*(self: ConcatenateOp, incomingGrad: Buffer): seq[Buffer] =
  var res: seq[Buffer] = @[]
  var startIdx = 0
  for i in 0 ..< self.buffers.len:
    if self.needsInputGrad[i]:
      let b = self.buffers[i]
      let endIdx = startIdx + b.shape[self.axis]
      var starts = newSeq[int](incomingGrad.shape.len)
      var ends = incomingGrad.shape
      starts[self.axis] = startIdx
      ends[self.axis] = endIdx
      res.add(incomingGrad.slice(starts, ends))
      startIdx = endIdx
    else:
      res.add(nil)
      startIdx += self.buffers[i].shape[self.axis]
  return res

# Dot (Matrix Multiplication)
type DotOp* = ref object of Operation
  firstBuffer, secondBuffer: Buffer
method forward*(self: DotOp, args: seq[Buffer]): Buffer =
  self.firstBuffer = args[0]
  self.secondBuffer = args[1]
  return dot2d(args[0], args[1])
method backward*(self: DotOp, incomingGrad: Buffer): seq[Buffer] =
  var g1: Buffer = nil
  if self.needsInputGrad[0]:
    var permDims = (0 ..< self.secondBuffer.shape.len-2).toSeq()
    permDims.add(self.secondBuffer.shape.len-1)
    permDims.add(self.secondBuffer.shape.len-2)
    let bt = self.secondBuffer.permute(permDims)
    var grad = dot2d(incomingGrad, bt)
    if grad.shape.len > self.firstBuffer.shape.len:
      var axes: seq[int] = @[]
      for i in 0 ..< grad.shape.len - self.firstBuffer.shape.len:
        axes.add(i)
      grad = grad.sum(axes).reshape(self.firstBuffer.shape)
    g1 = grad

  var g2: Buffer = nil
  if self.needsInputGrad[1]:
    var permDims = (0 ..< self.firstBuffer.shape.len-2).toSeq()
    permDims.add(self.firstBuffer.shape.len-1)
    permDims.add(self.firstBuffer.shape.len-2)
    let at = self.firstBuffer.permute(permDims)
    var grad = dot2d(at, incomingGrad)
    # Sum over batch dimensions if necessary
    if grad.shape.len > self.secondBuffer.shape.len:
      var axes: seq[int] = @[]
      for i in 0 ..< grad.shape.len - self.secondBuffer.shape.len:
        axes.add(i)
      grad = grad.sum(axes).reshape(self.secondBuffer.shape)
    g2 = grad
  return @[g1, g2]
