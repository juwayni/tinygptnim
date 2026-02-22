import std/[re, tables, strutils, sequtils, algorithm]

type
  BPETokenizer* = ref object
    pattern*: string
    merges*: Table[(int, int), int]
    vocab*: Table[int, seq[byte]]
    specialTokens*: Table[string, int]
    inverseSpecialTokens*: Table[int, string]

proc newBPETokenizer*(pattern: string = ""): BPETokenizer =
  new(result)
  result.pattern = pattern
  result.merges = initTable[(int, int), int]()
  result.vocab = initTable[int, seq[byte]]()
  for i in 0 .. 255:
    result.vocab[i] = @[i.byte]
  result.specialTokens = initTable[string, int]()
  result.inverseSpecialTokens = initTable[int, string]()

proc getStats(ids: seq[int], counts: var Table[(int, int), int]) =
  for i in 0 ..< ids.len - 1:
    let pair = (ids[i], ids[i+1])
    counts[pair] = counts.getOrDefault(pair, 0) + 1

proc merge(ids: seq[int], pair: (int, int), idx: int): seq[int] =
  result = @[]
  var i = 0
  while i < ids.len:
    if i < ids.len - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
      result.add(idx)
      i += 2
    else:
      result.add(ids[i])
      i += 1

proc train*(self: BPETokenizer, text: string, vocabSize: int, verbose: bool = false) =
  assert vocabSize >= 256
  let numMerges = vocabSize - 256

  # Simplified chunking without re to avoid libpcre dependency
  var chunks: seq[seq[int]] = @[]
  # Just split by spaces for a basic implementation
  for word in text.split(' '):
    var ids: seq[int] = @[]
    for c in word: ids.add(c.ord)
    if ids.len > 0:
      ids.add(' '.ord) # Re-add space
      chunks.add(ids)

  for i in 0 ..< numMerges:
    var stats = initTable[(int, int), int]()
    for chunk in chunks:
      getStats(chunk, stats)

    if stats.len == 0: break

    var bestPair: (int, int)
    var maxCount = -1
    for pair, count in stats:
      if count > maxCount:
        maxCount = count
        bestPair = pair

    let idx = 256 + i
    for j in 0 ..< chunks.len:
      chunks[j] = merge(chunks[j], bestPair, idx)

    self.merges[bestPair] = idx
    self.vocab[idx] = self.vocab[bestPair[0]] & self.vocab[bestPair[1]]

    if verbose:
      echo "merge ", i+1, "/", numMerges, ": ", bestPair, " -> ", idx

proc encodeBytes(self: BPETokenizer, b: seq[byte]): seq[int] =
  var ids = b.mapIt(it.int)
  while ids.len >= 2:
    var stats = initTable[(int, int), int]()
    getStats(ids, stats)

    var bestPair: (int, int)
    var minMergeIdx = int.high
    var found = false

    for pair, count in stats:
      if pair in self.merges:
        let mergeIdx = self.merges[pair]
        if mergeIdx < minMergeIdx:
          minMergeIdx = mergeIdx
          bestPair = pair
          found = true

    if not found: break
    ids = merge(ids, bestPair, self.merges[bestPair])
  return ids

proc encode*(self: BPETokenizer, text: string): seq[int] =
  result = @[]
  # Basic encoding
  result = self.encodeBytes(text.toOpenArrayByte(0, text.len-1).toSeq())

proc decode*(self: BPETokenizer, ids: seq[int]): string =
  var bytes: seq[byte] = @[]
  for id in ids:
    if id in self.vocab:
      bytes.add(self.vocab[id])
    elif id in self.inverseSpecialTokens:
      let s = self.inverseSpecialTokens[id]
      for c in s: bytes.add(c.byte)

  result = ""
  for b in bytes:
    result.add(b.char)

proc registerSpecialTokens*(self: BPETokenizer, specialTokens: Table[string, int]) =
  self.specialTokens = specialTokens
  for k, v in specialTokens:
    self.inverseSpecialTokens[v] = k
    self.vocab[v] = k.toOpenArrayByte(0, k.len-1).toSeq()

proc save*(self: BPETokenizer, filePrefix: string) =
  let modelFile = filePrefix & ".model"
  var f = open(modelFile, fmWrite)
  f.writeLine(self.pattern)
  f.writeLine(self.specialTokens.len)
  for k, v in self.specialTokens:
    f.writeLine(k & " " & $v)
  # Write merges
  # Sort merges by value to ensure consistency
  var sortedMerges: seq[((int, int), int)] = @[]
  for k, v in self.merges: sortedMerges.add((k, v))
  sortedMerges.sort(proc(x, y: ((int, int), int)): int = cmp(x[1], y[1]))
  for m in sortedMerges:
    f.writeLine($m[0][0] & " " & $m[0][1])
  f.close()

proc load*(self: BPETokenizer, modelFile: string) =
  var f = open(modelFile, fmRead)
  self.pattern = f.readLine()
  let numSpecial = f.readLine().parseInt()
  self.specialTokens = initTable[string, int]()
  self.inverseSpecialTokens = initTable[int, string]()
  for i in 0 ..< numSpecial:
    let line = f.readLine().split(' ')
    self.specialTokens[line[0]] = line[1].parseInt()
    self.inverseSpecialTokens[line[1].parseInt()] = line[0]

  self.merges = initTable[(int, int), int]()
  self.vocab = initTable[int, seq[byte]]()
  for i in 0 .. 255:
    self.vocab[i] = @[i.byte]

  var idx = 256
  var line: string
  while f.readLine(line):
    let parts = line.split(' ')
    if parts.len == 2:
      let p0 = parts[0].parseInt()
      let p1 = parts[1].parseInt()
      self.merges[(p0, p1)] = idx
      self.vocab[idx] = self.vocab[p0] & self.vocab[p1]
      idx += 1

  for k, v in self.specialTokens:
    self.vocab[v] = k.toOpenArrayByte(0, k.len-1).toSeq()
  f.close()
