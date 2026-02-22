import std/[tables, math, sequtils]
import ./tensor
import ./module
import ./buffer
import ./mlops
import ./utils

type
  FullyConnectedLayer* = ref object of Module
    weights*: Tensor
    bias*: Tensor
    hasBias*: bool

proc newFullyConnectedLayer*(inputDims, outputDims: int, bias: bool = true): FullyConnectedLayer =
  new(result)
  result.initModule()
  let scale = sqrt(1.0 / inputDims.float32)
  result.weights = uniformTensor(@[inputDims, outputDims], -scale, scale, true)
  result.hasBias = bias
  if bias:
    result.bias = uniformTensor(@[outputDims], -scale, scale, true)

method parameters*(self: FullyConnectedLayer): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  result["weights"] = self.weights
  if self.hasBias:
    result["bias"] = self.bias

proc forward*(self: FullyConnectedLayer, x: Tensor): Tensor =
  if self.hasBias:
    return x.dot(self.weights) + self.bias
  else:
    return x.dot(self.weights)

type
  Embedding* = ref object of Module
    embeddings*: Tensor
    numEmbeddings*, embeddingDim*: int

proc newEmbedding*(numEmbeddings, embeddingDim: int): Embedding =
  new(result)
  result.initModule()
  result.numEmbeddings = numEmbeddings
  result.embeddingDim = embeddingDim
  result.embeddings = normalTensor(@[numEmbeddings, embeddingDim], requiresGrad = true)

method parameters*(self: Embedding): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  result["embeddings"] = self.embeddings

proc forward*(self: Embedding, indices: Tensor): Tensor =
  let op = EmbeddingOp(needsInputGrad: @[self.embeddings.requiresGrad, false])
  return applyOp(op, @[self.embeddings, indices])

type
  LayerNorm* = ref object of Module
    weights*, bias*: Tensor
    normalizedShape*: seq[int]
    eps*: float32
    elementwiseAffine*: bool

proc newLayerNorm*(normalizedShape: seq[int], eps: float32 = 1e-5f32, elementwiseAffine: bool = true): LayerNorm =
  new(result)
  result.initModule()
  result.normalizedShape = normalizedShape
  result.eps = eps
  result.elementwiseAffine = elementwiseAffine
  if elementwiseAffine:
    result.weights = onesTensor(normalizedShape, true)
    result.bias = zerosTensor(normalizedShape, true)

method parameters*(self: LayerNorm): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  if self.elementwiseAffine:
    result["weights"] = self.weights
    result["bias"] = self.bias

proc forward*(self: LayerNorm, x: Tensor): Tensor =
  let axes = (0 ..< self.normalizedShape.len).mapIt(x.ndim - 1 - it)
  let mean = x.mean(axes, keepdim = true)
  let meanSquare = (x * x).mean(axes, keepdim = true)
  let variance = meanSquare - (mean * mean)

  var res = (x - mean) / ((variance + self.eps).pow(0.5f32))
  if self.elementwiseAffine:
    res = res * self.weights + self.bias
  return res

type
  MLP* = ref object of Module
    layers*: seq[FullyConnectedLayer]
    activationFn*: string

proc newMLP*(inputDims: int, hiddenDims: seq[int], activationFn: string, bias: bool = true): MLP =
  new(result)
  result.initModule()
  result.activationFn = activationFn
  result.layers = @[]
  var currentInputDims = inputDims
  for h in hiddenDims:
    result.layers.add(newFullyConnectedLayer(currentInputDims, h, bias))
    currentInputDims = h

method parameters*(self: MLP): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for i, l in self.layers:
    let params = l.parameters()
    for k, v in params:
      result["layers." & $i & "." & k] = v

proc forward*(self: MLP, x: Tensor): Tensor =
  var res = x
  for l in self.layers:
    res = l.forward(res)
    if self.activationFn == "relu":
      res = res.relu()
  return res

type
  CasualSelfAttention* = ref object of Module
    embeddingDim*, maxSeqLength*, numHeads*, headDim*: int
    scaleFactor*: float32
    query*, key*, value*, outLayer*: FullyConnectedLayer
    casualMask*, casualValue*: Tensor

proc newCasualSelfAttention*(embeddingDim, maxSeqLength, numHeads: int): CasualSelfAttention =
  new(result)
  result.initModule()
  result.embeddingDim = embeddingDim
  result.maxSeqLength = maxSeqLength
  result.numHeads = numHeads
  result.headDim = embeddingDim div numHeads
  result.scaleFactor = 1.0f32 / sqrt(embeddingDim.float32)

  result.query = newFullyConnectedLayer(embeddingDim, embeddingDim, false)
  result.key = newFullyConnectedLayer(embeddingDim, embeddingDim, false)
  result.value = newFullyConnectedLayer(embeddingDim, embeddingDim, false)
  result.outLayer = newFullyConnectedLayer(embeddingDim, embeddingDim, false)

  result.casualMask = onesTensor(@[1, 1, maxSeqLength, maxSeqLength]).tril()
  # casualValue is used to set -inf
  let infBuffer = newBuffer(@[1, 1, 1, 1])
  infBuffer.data[0] = -Inf
  result.casualValue = newTensor(infBuffer).expand(@[1, 1, maxSeqLength, maxSeqLength]).tril(-1).transpose(3, 2)

method parameters*(self: CasualSelfAttention): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for k, v in self.query.parameters(): result["query." & k] = v
  for k, v in self.key.parameters(): result["key." & k] = v
  for k, v in self.value.parameters(): result["value." & k] = v
  for k, v in self.outLayer.parameters(): result["out." & k] = v

proc forward*(self: CasualSelfAttention, x: Tensor): Tensor =
  let batchSize = x.shape[0]
  let seqLength = x.shape[1]
  let embedDim = x.shape[2]

  let q = self.query.forward(x).reshape(@[batchSize, seqLength, self.numHeads, self.headDim]).transpose(1, 2)
  let k = self.key.forward(x).reshape(@[batchSize, seqLength, self.numHeads, self.headDim]).transpose(1, 2)
  let v = self.value.forward(x).reshape(@[batchSize, seqLength, self.numHeads, self.headDim]).transpose(1, 2)

  var scores = q.dot(k.transpose(2, 3)) * self.scaleFactor

  let currentMask = self.casualMask.slice(@[0, 0, 0, 0], @[1, 1, seqLength, seqLength])
  let currentValue = self.casualValue.slice(@[0, 0, 0, 0], @[1, 1, seqLength, seqLength])

  scores = scores * currentMask
  scores = scores + currentValue

  let weights = scores.softmax(3)
  var output = weights.dot(v)
  output = output.transpose(1, 2).reshape(@[batchSize, seqLength, embedDim])
  return self.outLayer.forward(output)

type
  TransformerBlock* = ref object of Module
    ln1*, ln2*: LayerNorm
    attn*: CasualSelfAttention
    mlp*: MLP

proc newTransformerBlock*(embeddingDim, maxSeqLength, numHeads: int): TransformerBlock =
  new(result)
  result.initModule()
  result.ln1 = newLayerNorm(@[embeddingDim])
  result.attn = newCasualSelfAttention(embeddingDim, maxSeqLength, numHeads)
  result.ln2 = newLayerNorm(@[embeddingDim])
  result.mlp = newMLP(embeddingDim, @[4 * embeddingDim, embeddingDim], "relu")

method parameters*(self: TransformerBlock): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for k, v in self.ln1.parameters(): result["ln1." & k] = v
  for k, v in self.attn.parameters(): result["attn." & k] = v
  for k, v in self.ln2.parameters(): result["ln2." & k] = v
  for k, v in self.mlp.parameters(): result["mlp." & k] = v

proc forward*(self: TransformerBlock, x: Tensor): Tensor =
  var res = x + self.attn.forward(self.ln1.forward(x))
  res = res + self.mlp.forward(self.ln2.forward(res))
  return res

type
  GPT* = ref object of Module
    embeddingLayer*, positionEmbeddingLayer*: Embedding
    transformerBlocks*: seq[TransformerBlock]
    layerNorm*: LayerNorm
    head*: FullyConnectedLayer
    maxSeqLength*, vocabSize*, numLayers*: int

proc newGPT*(maxSeqLength, vocabSize, numLayers, numHeads, embeddingDim: int): GPT =
  new(result)
  result.initModule()
  result.maxSeqLength = maxSeqLength
  result.vocabSize = vocabSize
  result.numLayers = numLayers

  result.embeddingLayer = newEmbedding(vocabSize, embeddingDim)
  result.positionEmbeddingLayer = newEmbedding(maxSeqLength, embeddingDim)
  result.transformerBlocks = @[]
  for _ in 0 ..< numLayers:
    result.transformerBlocks.add(newTransformerBlock(embeddingDim, maxSeqLength, numHeads))
  result.layerNorm = newLayerNorm(@[embeddingDim])
  result.head = newFullyConnectedLayer(embeddingDim, vocabSize, false)

method parameters*(self: GPT): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for k, v in self.embeddingLayer.parameters(): result["tok_emb." & k] = v
  for k, v in self.positionEmbeddingLayer.parameters(): result["pos_emb." & k] = v
  for i, b in self.transformerBlocks:
    for k, v in b.parameters(): result["blocks." & $i & "." & k] = v
  for k, v in self.layerNorm.parameters(): result["ln_f." & k] = v
  for k, v in self.head.parameters(): result["head." & k] = v

proc forward*(self: GPT, tokenIds: Tensor): Tensor =
  let batchSize = tokenIds.shape[0]
  let numTokens = tokenIds.shape[1]

  let tokEmb = self.embeddingLayer.forward(tokenIds)

  # Positional encoding
  var posData = newSeq[float32](batchSize * numTokens)
  for i in 0 ..< batchSize:
    for j in 0 ..< numTokens:
      posData[i * numTokens + j] = j.float32
  let posTensor = newTensor(posData, @[batchSize, numTokens])
  let posEmb = self.positionEmbeddingLayer.forward(posTensor)

  var x = tokEmb + posEmb
  for blk in self.transformerBlocks:
    x = blk.forward(x)
  x = self.layerNorm.forward(x)
  return self.head.forward(x)

proc generateGreedy*(self: GPT, tokenIds: Tensor, maxNewTokens: int): Tensor =
  var currentTokens = tokenIds
  let itWasTraining = self.training
  self.eval()

  for _ in 0 ..< maxNewTokens:
    let condTokens = if currentTokens.shape[1] > self.maxSeqLength:
                       currentTokens.slice(@[0, currentTokens.shape[1] - self.maxSeqLength], @[currentTokens.shape[0], currentTokens.shape[1]])
                     else:
                       currentTokens

    let logits = self.forward(condTokens)
    let lastLogits = logits.slice(@[0, logits.shape[1] - 1, 0], @[logits.shape[0], logits.shape[1], logits.shape[2]])
    let probs = lastLogits.softmax(2)

    let probData = probs.buffer.toContiguous().data
    var maxIdx = 0
    var maxVal = probData[0]
    for i in 1 ..< probData.len:
      if probData[i] > maxVal:
        maxVal = probData[i]
        maxIdx = i

    let nextToken = newTensor(@[maxIdx.float32], @[1, 1])
    currentTokens = concatenate(@[currentTokens, nextToken], 1)

  if itWasTraining: self.train()
  return currentTokens
