import tinygpt_nim/tokenizer
import std/tables

let tok = newBPETokenizer()
let text = "hello hello world world world"
tok.train(text, 260, true)

let encoded = tok.encode("hello world")
echo "Encoded: ", encoded
echo "Decoded: ", tok.decode(encoded)

tok.save("test_tok")
let tok2 = newBPETokenizer()
tok2.load("test_tok.model")
echo "Decoded from loaded: ", tok2.decode(tok2.encode("hello world"))
