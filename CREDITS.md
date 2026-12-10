# Credits

- **llama.cpp and ggml** (The ggml authors, MIT). PVC is a patch series on top of llama.cpp. [Upstream license](licenses/llama.cpp.txt)
- **Astra** wrote the three Tesla M40 decode kernels in patches 0009, 0010 and 0011: the one-thread-per-row float gather, the masked-tile skip in the tile flash-attention kernel and the grouped stable top-k.
- **Douglas Rawson** wrote the rest of the series.
- Parts of the series and its documentation were written with Claude (Anthropic); those commits carry a co-author line.
