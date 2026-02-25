import std/tables
import ./tensor

type
  Module* = ref object of RootObj
    training*: bool

proc initModule*(self: Module) =
  self.training = true

method parameters*(self: Module): Table[string, Tensor] {.base.} =
  return initTable[string, Tensor]()

method trainableParameters*(self: Module): Table[string, Tensor] {.base.} =
  let allParams = self.parameters()
  result = initTable[string, Tensor]()
  for k, v in allParams:
    if v.requiresGrad:
      result[k] = v

method train*(self: Module, mode: bool = true) {.base.} =
  self.training = mode

proc eval*(self: Module) =
  self.train(false)

method update*(self: Module, params: Table[string, Tensor]) {.base.} =
  let myParams = self.parameters()
  for k, v in params:
    if k in myParams:
      myParams[k].assign(v)

method zeroGrad*(self: Module) {.base.} =
  let params = self.trainableParameters()
  for k, v in params:
    v.zeroGrad()
