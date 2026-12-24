| model                          |       size |     params | backend    | ngl | n_ubatch | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | -----: | -----: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.75 GiB |    32.91 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |           pp512 |       1084.50 ± 6.40 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.75 GiB |    32.91 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |          pp4096 |       1882.85 ± 6.24 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.75 GiB |    32.91 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |           tg128 |         76.66 ± 0.02 |

build: unknown (0)
