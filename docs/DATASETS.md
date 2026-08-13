# Datasets

The paper evaluates:

| Dataset | Classes | Train images | Test images | Released loader |
|---|---:|---:|---:|---|
| CIFAR-10 | 10 | 50,000 | 10,000 | Not yet included |
| CIFAR-100 | 100 | 50,000 | 10,000 | Yes |
| Flowers-102 | 102 | 8,189 total | Official split | Not yet included |
| Chaoyang | 4 | 4,021 | 2,139 | Not yet included |
| CUB-200-2011 | 200 | 5,994 | 5,794 | Not yet included |
| Tiny-ImageNet | 200 | 100,000 | Official validation split | Not yet included |

Dataset images are not included in this repository. The released CIFAR-100 entry point downloads and verifies CIFAR-100 under the directory supplied with `--data-dir`. Users are responsible for complying with each dataset's license and terms.
