import tinygpt_nim/buffer
import tinygpt_nim/utils

let b1 = newBuffer(@[2, 2])
b1.data = @[1.0f32, 2.0, 3.0, 4.0]
let b2 = newBuffer(@[2, 2])
b2.data = @[5.0f32, 6.0, 7.0, 8.0]

let b3 = b1 + b2
echo b3.data

let b4 = b1 * 2.0f32
echo b4.data

let b5 = b1.sum(@[])
echo b5.data
