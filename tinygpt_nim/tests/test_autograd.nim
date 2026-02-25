import tinygpt_nim/buffer
import tinygpt_nim/tensor
import std/sequtils

let x = newTensor(@[2.0f32], @[1], true)
let y = x * x + 3.0f32 * x
y.backward()

echo "x.data: ", x.buffer.data
echo "x.grad: ", x.grad.buffer.data # Expected: 2*2 + 3 = 7

let a = newTensor(@[1.0f32, 2.0, 3.0, 4.0], @[2, 2], true)
let b = a.sum(@[0, 1])
b.backward()
echo "a.grad: ", a.grad.buffer.data # Expected: @[1, 1, 1, 1]
