import ./tensor
import ./module

type
  CrossEntropyLoss* = ref object of Module

proc newCrossEntropyLoss*(): CrossEntropyLoss =
  new(result)
  result.initModule()

proc forward*(self: CrossEntropyLoss, logits, labels: Tensor): Tensor =
  let axis = logits.ndim - 1
  let logProbs = logits.logSoftmax(axis)
  let loss = -(logProbs * labels).sum(@[axis])
  return loss
