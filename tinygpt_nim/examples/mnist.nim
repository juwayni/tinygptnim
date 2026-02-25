import std/[os, times, math, random, strformat, sequtils, tables]
import tinygpt_nim/[tensor, nn, optimizers, losses, buffer, module]

# Simple accuracy calculation
proc calculateAccuracy(predictions, labels: Tensor): float32 =
  # predictions shape [batch, 10], labels shape [batch, 10]
  let pData = predictions.buffer.toContiguous().data
  let lData = labels.buffer.toContiguous().data
  let batchSize = predictions.shape[0]
  let numClasses = predictions.shape[1]

  var correct = 0
  for i in 0 ..< batchSize:
    var maxIdx = 0
    var maxVal = pData[i * numClasses]
    for j in 1 ..< numClasses:
      if pData[i * numClasses + j] > maxVal:
        maxVal = pData[i * numClasses + j]
        maxIdx = j

    if lData[i * numClasses + maxIdx] == 1.0f32:
      correct += 1
  return correct.float32 / batchSize.float32

type
  MNISTModel = ref object of Module
    mlp: MLP
    classificationLayer: FullyConnectedLayer

proc newMNISTModel(): MNISTModel =
  new(result)
  result.initModule()
  result.mlp = newMLP(784, @[32], "relu")
  result.classificationLayer = newFullyConnectedLayer(32, 10, false)

method parameters*(self: MNISTModel): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for k, v in self.mlp.parameters(): result["mlp." & k] = v
  for k, v in self.classificationLayer.parameters(): result["head." & k] = v

proc forward*(self: MNISTModel, x: Tensor): Tensor =
  return self.classificationLayer.forward(self.mlp.forward(x))

if isMainModule:
  # Use dummy data for demonstration if MNIST not found
  echo "MNIST Nim Example"
  let batchSize = 64
  let trainImg = onesTensor(@[batchSize, 784])
  let trainLabels = zerosTensor(@[batchSize, 10])
  # Set some labels
  for i in 0 ..< batchSize:
    trainLabels.buffer.data[i * 10 + (i mod 10)] = 1.0f32

  let model = newMNISTModel()
  let opt = newSGD(model, 0.1, 0.9)
  let lossFn = newCrossEntropyLoss()

  for epoch in 1..5:
    let tic = cpuTime()
    opt.zeroGrad()
    let output = model.forward(trainImg)
    let loss = lossFn.forward(output, trainLabels)
    let meanLoss = loss.sum(@[0]) / batchSize.float32

    meanLoss.backward()
    opt.update()
    let toc = cpuTime()

    let acc = calculateAccuracy(output, trainLabels)
    echo &"[TRAIN][Epoch {epoch}] loss = {meanLoss.buffer.data[0]:.4f} | accuracy = {acc:.4f} | time = {toc - tic:.3f}s"
