| model                          |       size |     params | backend    | ngl | n_ubatch | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | -----: | -----: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.01 GiB |    31.58 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |           pp512 |       1129.26 ± 7.57 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.01 GiB |    31.58 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |          pp4096 |      1920.55 ± 13.39 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.01 GiB |    31.58 B | SYCL       |  99 |     2048 |   q8_0 |   q8_0 |   1 |           tg128 |         76.40 ± 0.24 |

build: unknown (0)
