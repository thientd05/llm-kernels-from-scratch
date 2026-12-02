# P05 — SwiGLU và RoPE

_Chưa bắt đầu._

Hai op element-wise, memory-bound. FP16 vào/ra, tính trong FP32. Chỉ tiêu: ≥ 80% băng thông copy đo ở P01. So đúng/sai với Hugging Face.

## SwiGLU

`out = silu(gate) * up`, với `silu(x) = x · sigmoid(x)`. Input `[tokens, 2·d]` (gate | up nối nhau, như `silu_and_mul` của vLLM), output `[tokens, d]`.

Nằm trong MLP: `gate_up_proj → SwiGLU → down_proj`.

| Phiên bản | Kỹ thuật |
|---|---|
| v0 | Hai kernel: `silu(gate)` ra buffer tạm, rồi nhân với `up` |
| v1 | Fuse thành một kernel, một phần tử mỗi thread |
| v2 | `half2` / nạp 128-bit, nhiều phần tử mỗi thread |

## RoPE

Xoay từng cặp phần tử của Q và K theo vị trí token: `θ_i = pos · base^(-2i/d)`.

- Q `[tokens, n_heads, head_dim]`, K `[tokens, n_kv_heads, head_dim]` (GQA: K ít head hơn Q).
- Kiểu `rotate_half` của HF Llama: ghép cặp `(i, i + d/2)`, **không** phải `(2i, 2i+1)` như GPT-J.
- Nằm sau QKV proj, trước khi ghi KV cache và attention.

| Phiên bản | Kỹ thuật |
|---|---|
| v0 | Mỗi thread một cặp, tự tính cos/sin bằng `__sincosf` |
| v1 | Bảng `cos_sin_cache[max_pos, d/2]` tra theo `positions`; một block mỗi token; Q và K trong cùng kernel |
| v2 | Vector hóa; nạp cos/sin một lần mỗi token, dùng cho mọi head |
| v3 (mở rộng) | Fuse RoPE + ghi K/V vào paged KV cache (`reshape_and_cache`), dùng lại ở P11 và capstone |
