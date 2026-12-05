| model                          |       size |     params | backend    | ngl | n_ubatch | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | -----: | -----: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.75 GiB |    32.91 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |           pp512 |       1082.88 ± 7.23 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.75 GiB |    32.91 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |          pp4096 |       1902.11 ± 4.43 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.75 GiB |    32.91 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |           tg128 |         76.35 ± 0.26 |

build: unknown (0)
