import std/[tables, math]
import ./tensor
import ./module

type
  Optimizer* = ref object of RootObj
    module*: Module
    # state stores optimizer-specific data for each parameter.
    # Key is the pointer to the Tensor object.
    state*: Table[uint, Table[string, Tensor]]

proc initOptimizer*(self: Optimizer, module: Module) =
  self.module = module
  self.state = initTable[uint, Table[string, Tensor]]()

method applySingle*(self: Optimizer, param: Tensor, state: var Table[string, Tensor]): Tensor {.base.} =
  raise newException(CatchableError, "applySingle not implemented")

proc update*(self: Optimizer) =
  let params = self.module.trainableParameters()
  for k, p in params:
    let id = cast[uint](p)
    if id notin self.state:
      self.state[id] = initTable[string, Tensor]()
    let newP = self.applySingle(p, self.state[id])
    p.assign(newP)

proc zeroGrad*(self: Optimizer) =
  self.module.zeroGrad()

type
  SGD* = ref object of Optimizer
    lr*, momentum*, weightDecay*, dampening*: float32
    nesterov*: bool

proc newSGD*(module: Module, lr: float32, momentum: float32 = 0, weightDecay: float32 = 0, dampening: float32 = 0, nesterov: bool = false): SGD =
  new(result)
  result.initOptimizer(module)
  result.lr = lr
  result.momentum = momentum
  result.weightDecay = weightDecay
  result.dampening = dampening
  result.nesterov = nesterov

method applySingle*(self: SGD, p: Tensor, state: var Table[string, Tensor]): Tensor =
  if p.grad == nil: return p.detach()

  var grad = p.grad
  if self.weightDecay != 0:
    grad = grad + p.detach() * self.weightDecay

  if self.momentum <= 0:
    return p.detach() - grad * self.lr

  if "v" notin state:
    state["v"] = zerosTensor(p.shape)

  var v = state["v"]
  v.assign(v * self.momentum)
  if self.dampening > 0:
    v.assign(v + grad * (1.0f32 - self.dampening))
  else:
    v.assign(v + grad)

  var updateVal: Tensor
  if self.nesterov:
    updateVal = grad + v * self.momentum
  else:
    updateVal = v

  return p.detach() - updateVal * self.lr

type
  Adam* = ref object of Optimizer
    lr*, beta1*, beta2*, eps*: float32

proc newAdam*(module: Module, lr: float32, beta1: float32 = 0.9, beta2: float32 = 0.999, eps: float32 = 1e-8): Adam =
  new(result)
  result.initOptimizer(module)
  result.lr = lr
  result.beta1 = beta1
  result.beta2 = beta2
  result.eps = eps

method applySingle*(self: Adam, p: Tensor, state: var Table[string, Tensor]): Tensor =
  if p.grad == nil: return p.detach()

  if "m" notin state: state["m"] = zerosTensor(p.shape)
  if "v" notin state: state["v"] = zerosTensor(p.shape)

  let m = state["m"]
  let v = state["v"]

  m.assign(m * self.beta1 + p.grad * (1.0f32 - self.beta1))
  v.assign(v * self.beta2 + (p.grad * p.grad) * (1.0f32 - self.beta2))

  return p.detach() - m * self.lr / (v.pow(0.5f32) + self.eps)
