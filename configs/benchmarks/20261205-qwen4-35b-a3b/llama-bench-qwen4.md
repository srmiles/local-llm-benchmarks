| model                          |       size |     params | backend    | ngl | n_ubatch | type_k | type_v |  fa | ot                    |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | -----: | -----: | --: | --------------------- | --------------: | -------------------: |
| qwen4exp 35B.A3B Q3_K - Medium |  28.75 GiB |    56.38 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |           pp512 |       1297.65 ± 1.94 |
| qwen4exp 35B.A3B Q3_K - Medium |  28.75 GiB |    56.38 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |          pp4096 |       1548.15 ± 5.58 |
| qwen4exp 35B.A3B Q3_K - Medium |  28.75 GiB |    56.38 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |           tg128 |         55.34 ± 0.29 |

build: unknown (0)
