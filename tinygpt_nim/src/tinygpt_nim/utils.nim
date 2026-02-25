import std/[strutils, re, tables, json, options, algorithm]

type
  DType* = enum
    dtFloat32,
    dtInt32,
    dtBool

proc deduceDType*(val: float32): DType = dtFloat32
proc deduceDType*(val: int32): DType = dtInt32
proc deduceDType*(val: bool): DType = dtBool

# Tree utilities are harder in Nim without a common base class or algebraic data type.
# For now, we'll implement what's needed for the project.
# Often in Nim, we use generics or specific types.

proc argsort*[T](x: seq[T]): seq[int] =
  result = newSeq[int](x.len)
  for i in 0 ..< x.len:
    result[i] = i
  result.sort(proc (i, j: int): int =
    cmp(x[i], x[j])
  )

proc parseValue*(inputStr: string): JsonNode =
  if inputStr == "True": return newJBool(true)
  if inputStr == "False": return newJBool(false)
  if inputStr == "inf": return newJFloat(Inf)
  if inputStr == "-inf": return newJFloat(-Inf)

  try:
    if inputStr.contains('.'):
      return newJFloat(parseFloat(inputStr))
    else:
      return newJInt(parseInt(inputStr))
  except ValueError:
    if inputStr.startsWith("[") and inputStr.endsWith("]"):
      # Basic list parsing
      let content = inputStr[1 .. ^2]
      var items = newJArray()
      if content.strip().len > 0:
        for item in content.split(','):
          items.add(parseValue(item.strip()))
      return items
    raise newException(ValueError, "Unsupported format: " & inputStr)
