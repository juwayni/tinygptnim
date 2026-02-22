import std/[math, random, sequtils]
import ./tensor
import ./tokenizer

type
  Dataset* = ref object of RootObj

method len*(self: Dataset): int {.base.} = 0
method get*(self: Dataset, idx: int): seq[seq[int]] {.base.} = @[]

type
  TextDataset* = ref object of Dataset
    tokenIds*: seq[int]
    maxSeqLength*: int

proc newTextDataset*(text: string, tokenizer: BPETokenizer, maxSeqLength: int): TextDataset =
  new(result)
  result.tokenIds = tokenizer.encode(text)
  result.maxSeqLength = maxSeqLength

method len*(self: TextDataset): int =
  return self.tokenIds.len - self.maxSeqLength - 1

method get*(self: TextDataset, idx: int): seq[seq[int]] =
  let x = self.tokenIds[idx ..< idx + self.maxSeqLength]
  let y = self.tokenIds[idx + 1 .. idx + self.maxSeqLength]
  return @[x, y]

type
  DatasetHandler* = ref object
    dataset*: Dataset
    batchSize*: int
    shuffle*: bool
    indices*: seq[int]
    pos*: int

proc newDatasetHandler*(dataset: Dataset, batchSize: int, shuffle: bool = false): DatasetHandler =
  new(result)
  result.dataset = dataset
  result.batchSize = batchSize
  result.shuffle = shuffle
  result.indices = (0 ..< dataset.len()).toSeq()
  result.pos = 0

proc len*(self: DatasetHandler): int =
  return self.dataset.len() div self.batchSize

iterator items*(self: DatasetHandler): (Tensor, Tensor) =
  var indices = self.indices
  if self.shuffle:
    shuffle(indices)

  for b in 0 ..< self.len():
    var batchX: seq[float32] = @[]
    var batchY: seq[float32] = @[]
    for i in 0 ..< self.batchSize:
      let idx = indices[b * self.batchSize + i]
      let item = self.dataset.get(idx)
      for val in item[0]: batchX.add(val.float32)
      for val in item[1]: batchY.add(val.float32)

    let seqLen = TextDataset(self.dataset).maxSeqLength
    let x = newTensor(batchX, @[self.batchSize, seqLen])
    let y = newTensor(batchY, @[self.batchSize, seqLen])
    yield (x, y)

iterator pairs*(self: DatasetHandler): (int, (Tensor, Tensor)) =
  var i = 0
  for item in self.items():
    yield (i, item)
    i += 1
