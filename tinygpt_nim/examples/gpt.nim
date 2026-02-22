import std/[os, times, math, random, strformat, sequtils, tables]
import tinygpt_nim/[tensor, nn, optimizers, losses, buffer, module, tokenizer, dataset]

# Config
let vocab_size = 512
let max_seq_length = 8
let batch_size = 4
let num_epochs = 1

if isMainModule:
  echo "GPT Nim Example"

  let corpus = "hello world! this is a tiny gpt port in nim language. nim is fast and elegant."

  let tok = newBPETokenizer()
  tok.train(corpus, vocab_size, true)

  let ds = newTextDataset(corpus, tok, max_seq_length)
  let handler = newDatasetHandler(ds, batch_size, true)

  echo &"Dataset size: {ds.len()} sequences"

  let model = newGPT(max_seq_length, vocab_size, 1, 2, 16)
  let opt = newAdam(model, 0.001)
  let lossFn = newCrossEntropyLoss()

  for epoch in 1..num_epochs:
    for it, (batchX, batchY) in handler:
      opt.zeroGrad()

      let tic = cpuTime()
      let logits = model.forward(batchX)

      # Convert labels to one-hot
      var oneHotData = newSeq[float32](batch_size * max_seq_length * vocab_size)
      let yData = batchY.buffer.toContiguous().data
      for i in 0 ..< batchSize * max_seq_length:
        let val = yData[i].int
        if val < vocab_size:
          oneHotData[i * vocab_size + val] = 1.0f32

      let targets = newTensor(oneHotData, @[batch_size * max_seq_length, vocab_size])
      let logits_reshaped = logits.reshape(@[batch_size * max_seq_length, vocab_size])

      let loss = lossFn.forward(logits_reshaped, targets)
      let meanLoss = loss.mean(@[0])

      meanLoss.backward()
      opt.update()
      let toc = cpuTime()

      echo &"[Epoch {epoch}][It {it}] loss = {meanLoss.buffer.data[0]:.4f} | time = {toc - tic:.3f}s"

  # Inference
  echo "Generating..."
  let inputIds = tok.encode("hello")
  var inputTensor = newTensor(inputIds.mapIt(it.float32), @[1, inputIds.len])
  let output = model.generateGreedy(inputTensor, 10)
  let outIds = output.buffer.toContiguous().data.mapIt(it.int)
  echo "Output: ", tok.decode(outIds)
