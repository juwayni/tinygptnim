import std/unittest
import tinygpt_nim/[buffer, tensor, mlops, nn, optimizers, losses, tokenizer]

suite "TinyGPT Nim Port":
  test "Buffer SIMD Operations":
    let b1 = newBuffer(@[1.0f32, 2.0, 3.0, 4.0], @[2, 2])
    let b2 = newBuffer(@[5.0f32, 6.0, 7.0, 8.0], @[2, 2])
    let b3 = b1 + b2
    check b3.data == @[6.0f32, 8.0, 10.0, 12.0]

    let b4 = b1 * 2.0f32
    check b4.data == @[2.0f32, 4.0, 6.0, 8.0]

    let b5 = b1.sum(@[0, 1])
    check b5.data[0] == 10.0f32

  test "Autograd Engine":
    let x = newTensor(@[2.0f32], @[1], true)
    let y = x * x + 3.0f32 * x
    y.backward()
    check x.grad.buffer.data[0] == 7.0f32

  test "Matrix Multiplication (Dot)":
    let a = newTensor(@[1.0f32, 2.0, 3.0, 4.0], @[2, 2], true)
    let b = newTensor(@[1.0f32, 0.0, 0.0, 1.0], @[2, 2], true)
    let c = a.dot(b)
    check c.buffer.data == @[1.0f32, 2.0, 3.0, 4.0]

    c.sum(@[0, 1]).backward()
    check a.grad.buffer.data == @[1.0f32, 1.0, 1.0, 1.0]

  test "Softmax":
    let x = newTensor(@[1.0f32, 1.0, 1.0], @[1, 3])
    let y = x.softmax(1)
    for v in y.buffer.data:
      check abs(v - 0.333333) < 1e-5

  test "BPE Tokenizer":
    let tok = newBPETokenizer()
    tok.train("aaabbbccc", 259)
    let encoded = tok.encode("abc")
    check tok.decode(encoded) == "abc"
