import std/[tables, math, sequtils]
import ./buffer
import ./mlops
import ./utils

type
  Tensor* = ref object
    buffer*: Buffer
    requiresGrad*: bool
    grad*: Tensor
    gradFn*: GradientFunction
    isLeaf*: bool
    version*: int
    retainGrad*: bool
    pendingGradientsCount*: int
    accumulatedGradientToPropagate*: Buffer

  GradientFunction* = ref object
    operation*: Operation
    inputs*: seq[Tensor]
    inputVersions*: Table[uint, int] # Using pointer as key
    referenceSignalPropagated*: bool

proc newTensor*(data: Buffer, requiresGrad: bool = false): Tensor =
  new(result)
  result.buffer = data
  result.requiresGrad = requiresGrad
  result.isLeaf = true
  result.version = 0

proc newTensor*(data: seq[float32], shape: seq[int], requiresGrad: bool = false): Tensor =
  return newTensor(newBuffer(data, shape), requiresGrad)

proc newTensor*(val: float32, requiresGrad: bool = false): Tensor =
  return newTensor(@[val], @[1], requiresGrad)

proc id(t: Tensor): uint = cast[uint](t)

proc `shape`*(t: Tensor): seq[int] = t.buffer.shape
proc `ndim`*(t: Tensor): int = t.buffer.shape.len

# Autograd logic
proc incrementPendingGradients*(self: Tensor)
proc propagateReferenceSignal*(self: GradientFunction) =
  if not self.referenceSignalPropagated:
    self.referenceSignalPropagated = true
    for inputTensor in self.inputs:
      inputTensor.incrementPendingGradients()

proc propagateReferenceSignal*(self: Tensor) =
  if self.pendingGradientsCount == 0 and self.gradFn != nil:
    self.gradFn.propagateReferenceSignal()
  elif self.pendingGradientsCount > 0:
    self.pendingGradientsCount -= 1

proc incrementPendingGradients*(self: Tensor) =
  self.pendingGradientsCount += 1
  if self.gradFn != nil:
    self.gradFn.propagateReferenceSignal()

proc backward*(self: Tensor, incomingGradient: Buffer = nil, retainGraph: bool = false)

proc backward*(self: GradientFunction, incomingGradient: Buffer, retainGraph: bool = false) =
  if self.operation != nil:
    for inputTensor in self.inputs:
      if inputTensor.version != self.inputVersions[id(inputTensor)]:
        raise newException(CatchableError, "Tensor has been modified since its use in this operation")

    let gradients = self.operation.backward(incomingGradient)
    for i in 0 ..< self.inputs.len:
      if self.inputs[i] != nil and i < gradients.len and gradients[i] != nil:
        self.inputs[i].backward(gradients[i], retainGraph)

    self.referenceSignalPropagated = false

proc backward*(self: Tensor, incomingGradient: Buffer = nil, retainGraph: bool = false) =
  if not self.requiresGrad: return

  var startGrad = incomingGradient
  if startGrad == nil:
    if (self.ndim == 1 and self.shape[0] == 1) or self.ndim == 0:
      startGrad = ones(self.shape)
    else:
      raise newException(CatchableError, "backward can only be called on scalar tensors or with an existing gradient")

  # Iterative topological sort and backward
  var order: seq[Tensor] = @[]
  var visited: Table[uint, bool] = initTable[uint, bool]()

  proc buildOrder(t: Tensor) =
    if cast[uint](t) in visited: return
    visited[cast[uint](t)] = true
    if t.gradFn != nil:
      for input in t.gradFn.inputs:
        if input != nil: buildOrder(input)
    order.add(t)

  buildOrder(self)

  # Reset gradients for non-leafs if not retaining
  for i in countdown(order.len - 1, 0):
    let t = order[i]
    t.accumulatedGradientToPropagate = nil
    t.pendingGradientsCount = 0 # Not used in iterative

  self.accumulatedGradientToPropagate = startGrad

  for i in countdown(order.len - 1, 0):
    let t = order[i]
    let grad = t.accumulatedGradientToPropagate
    if grad == nil: continue

    if t.isLeaf or t.retainGrad:
      if t.grad == nil:
        t.grad = newTensor(grad)
      else:
        # Safety shape check
        var g = grad
        if g.shape != t.shape:
          # This shouldn't happen but let's be safe
          # sum over extra dims
          echo "Warning: shape mismatch in backward accumulation for ", cast[uint](t), " expected ", t.shape, " got ", g.shape
        t.grad.buffer = t.grad.buffer + g

    if t.gradFn != nil:
      let grads = t.gradFn.operation.backward(grad)
      for j in 0 ..< t.gradFn.inputs.len:
        let input = t.gradFn.inputs[j]
        if input != nil and j < grads.len and grads[j] != nil:
          if input.accumulatedGradientToPropagate == nil:
            input.accumulatedGradientToPropagate = grads[j]
          else:
            input.accumulatedGradientToPropagate = input.accumulatedGradientToPropagate + grads[j]

      if not retainGraph:
        t.gradFn = nil

# apply_op
proc applyOp*(operation: Operation, tensors: seq[Tensor]): Tensor =
  let needsInputGrad = tensors.mapIt(it.requiresGrad)
  let requiresGrad = needsInputGrad.anyIt(it)

  let buffers = tensors.mapIt(it.buffer)
  let outBuffer = operation.forward(buffers)

  result = newTensor(outBuffer, requiresGrad)
  if requiresGrad:
    let gradFn = GradientFunction(operation: operation, inputs: tensors)
    for t in tensors:
      gradFn.inputVersions[id(t)] = t.version
    result.gradFn = gradFn
    result.isLeaf = false

proc reshape*(x: Tensor, shape: seq[int]): Tensor =
  let op = newReshapeOp(shape)
  op.needsInputGrad = @[x.requiresGrad]
  return applyOp(op, @[x])

proc expand*(x: Tensor, shape: seq[int]): Tensor =
  let op = newExpandOp(shape)
  op.needsInputGrad = @[x.requiresGrad]
  return applyOp(op, @[x])

# Tensor operations
proc broadcasted(x, y: Tensor): (Tensor, Tensor) =
  var tx = x
  var ty = y
  if tx.shape == ty.shape: return (tx, ty)

  let ndimX = tx.ndim
  let ndimY = ty.ndim
  let delta = ndimX - ndimY

  if delta > 0:
    var newShapeY = newSeq[int](delta)
    for i in 0 ..< delta: newShapeY[i] = 1
    newShapeY.add(ty.shape)
    ty = ty.reshape(newShapeY)
  elif delta < 0:
    var newShapeX = newSeq[int](-delta)
    for i in 0 ..< -delta: newShapeX[i] = 1
    newShapeX.add(tx.shape)
    tx = tx.reshape(newShapeX)

  if tx.shape == ty.shape: return (tx, ty)

  let ndim = tx.ndim
  var finalShape = newSeq[int](ndim)
  for i in 0 ..< ndim:
    finalShape[i] = max(tx.shape[i], ty.shape[i])

  if tx.shape != finalShape: tx = tx.expand(finalShape)
  if ty.shape != finalShape: ty = ty.expand(finalShape)

  return (tx, ty)

# Basic operators
proc `+`*(x, y: Tensor): Tensor =
  let (bx, by) = broadcasted(x, y)
  let op = AddOp(needsInputGrad: @[bx.requiresGrad, by.requiresGrad])
  return applyOp(op, @[bx, by])

proc `*`*(x, y: Tensor): Tensor =
  let (bx, by) = broadcasted(x, y)
  let op = MulOp(needsInputGrad: @[bx.requiresGrad, by.requiresGrad])
  return applyOp(op, @[bx, by])

proc `-`*(x, y: Tensor): Tensor =
  let (bx, by) = broadcasted(x, y)
  let op = SubOp(needsInputGrad: @[bx.requiresGrad, by.requiresGrad])
  return applyOp(op, @[bx, by])

proc `/`*(x, y: Tensor): Tensor =
  let (bx, by) = broadcasted(x, y)
  let op = DivOp(needsInputGrad: @[bx.requiresGrad, by.requiresGrad])
  return applyOp(op, @[bx, by])

proc `+`*(x: Tensor, y: float32): Tensor = x + newTensor(y)
proc `+`*(x: float32, y: Tensor): Tensor = newTensor(x) + y
proc `*`*(x: Tensor, y: float32): Tensor = x * newTensor(y)
proc `*`*(x: float32, y: Tensor): Tensor = newTensor(x) * y
proc `-`*(x: Tensor, y: float32): Tensor = x - newTensor(y)
proc `-`*(x: float32, y: Tensor): Tensor = newTensor(x) - y
proc `/`*(x: Tensor, y: float32): Tensor = x / newTensor(y)
proc `/`*(x: float32, y: Tensor): Tensor = newTensor(x) / y

proc `-`*(x: Tensor): Tensor =
  let op = NegOp(needsInputGrad: @[x.requiresGrad])
  return applyOp(op, @[x])

proc sum*(x: Tensor, axes: seq[int], keepdim: bool = false): Tensor =
  let op = newSumOp(axes)
  op.needsInputGrad = @[x.requiresGrad]
  let res = applyOp(op, @[x])
  if keepdim:
    return res
  else:
    var newShape: seq[int] = @[]
    for i in 0 ..< res.ndim:
      if res.shape[i] != 1 or i notin axes:
        newShape.add(res.shape[i])
    return res.reshape(newShape)

proc max*(x: Tensor, axes: seq[int], keepdim: bool = false): Tensor =
  let op = newMaxOp(axes)
  op.needsInputGrad = @[x.requiresGrad]
  let res = applyOp(op, @[x])
  if keepdim:
    return res
  else:
    var newShape: seq[int] = @[]
    for i in 0 ..< res.ndim:
      if res.shape[i] != 1 or i notin axes:
        newShape.add(res.shape[i])
    return res.reshape(newShape)

proc relu*(x: Tensor): Tensor =
  let op = ReluOp(needsInputGrad: @[x.requiresGrad])
  return applyOp(op, @[x])

proc exp*(x: Tensor): Tensor =
  let op = ExpOp(needsInputGrad: @[x.requiresGrad])
  return applyOp(op, @[x])

proc log*(x: Tensor): Tensor =
  let op = LogOp(needsInputGrad: @[x.requiresGrad])
  return applyOp(op, @[x])

proc pow*(x: Tensor, exponent: float32): Tensor =
  let op = newPowOp(exponent)
  op.needsInputGrad = @[x.requiresGrad]
  return applyOp(op, @[x])

proc tril*(x: Tensor, diagonal: int = 0): Tensor =
  let op = newTrilOp(diagonal)
  op.needsInputGrad = @[x.requiresGrad]
  return applyOp(op, @[x])

proc permute*(x: Tensor, dims: seq[int]): Tensor =
  let op = newPermuteOp(dims)
  op.needsInputGrad = @[x.requiresGrad]
  return applyOp(op, @[x])

proc transpose*(x: Tensor, ax1, ax2: int): Tensor =
  var dims = (0 ..< x.ndim).toSeq()
  swap(dims[ax1], dims[ax2])
  return x.permute(dims)

proc slice*(x: Tensor, starts, ends: seq[int]): Tensor =
  # For now, no grad for slice
  return newTensor(x.buffer.slice(starts, ends), false)

proc dot*(x, y: Tensor): Tensor =
  let op = DotOp(needsInputGrad: @[x.requiresGrad, y.requiresGrad])
  return applyOp(op, @[x, y])

proc softmax*(x: Tensor, axis: int): Tensor =
  let x_max = x.max(@[axis])
  var x_max_reshaped = x_max
  if x_max.ndim != x.ndim:
    var newShape = x.shape
    for ax in @[axis]: newShape[ax] = 1
    x_max_reshaped = x_max.reshape(newShape)

  let x_exp = (x - x_max_reshaped.expand(x.shape)).exp()
  let x_sum = x_exp.sum(@[axis], keepdim = true)
  return x_exp / x_sum.expand(x.shape)

proc logSoftmax*(x: Tensor, axis: int): Tensor =
  let x_max = x.max(@[axis])
  var x_max_reshaped = x_max
  if x_max.ndim != x.ndim:
    var newShape = x.shape
    for ax in @[axis]: newShape[ax] = 1
    x_max_reshaped = x_max.reshape(newShape)

  let x_normalized = x - x_max_reshaped.expand(x.shape)
  return x_normalized - x_normalized.exp().sum(@[axis], keepdim = true).log().expand(x.shape)

proc concatenate*(tensors: seq[Tensor], axis: int): Tensor =
  let op = newConcatenateOp(axis)
  op.needsInputGrad = tensors.mapIt(it.requiresGrad)
  return applyOp(op, tensors)

proc mean*(x: Tensor, axes: seq[int], keepdim: bool = false): Tensor =
  let s = x.sum(axes, keepdim)
  var numel = 1.0f32
  for ax in axes:
    numel *= x.shape[ax].float32
  return s / numel

# Factory methods
proc uniformTensor*(shape: seq[int], low: float32 = 0.0, high: float32 = 1.0, requiresGrad: bool = false): Tensor =
  return newTensor(uniform(shape, low, high), requiresGrad)

proc normalTensor*(shape: seq[int], mu: float32 = 0.0, sigma: float32 = 1.0, requiresGrad: bool = false): Tensor =
  return newTensor(normal(shape, mu, sigma), requiresGrad)

proc zerosTensor*(shape: seq[int], requiresGrad: bool = false): Tensor =
  return newTensor(zeros(shape), requiresGrad)

proc onesTensor*(shape: seq[int], requiresGrad: bool = false): Tensor =
  return newTensor(ones(shape), requiresGrad)

proc assign*(self, other: Tensor) =
  if self.shape != other.shape:
    echo "Assign failed: self.shape=", self.shape, " other.shape=", other.shape
    raise newException(CatchableError, "Shape mismatch in assign")
  self.buffer = other.buffer
  self.version += 1

proc detach*(self: Tensor): Tensor =
  return newTensor(self.buffer, false)

proc zeroGrad*(self: Tensor) =
  self.grad = nil
