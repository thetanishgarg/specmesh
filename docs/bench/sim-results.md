| link | strategy | users | tok/s per user | TPOT p95 (ms) | tokens/round | nodes/token | bytes/token | server busy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wifi | plain | 1 | 25.5 | 39.2 | 1.00 | 0.00 | 56 | 53% |
| wifi | plain | 4 | 23.0 | 43.4 | 1.00 | 0.00 | 56 | 98% |
| wifi | plain | 16 | 21.9 | 45.6 | 1.00 | 0.00 | 56 | 98% |
| wifi | naive | 1 | 42.5 | 17.3 | 2.37 | 1.69 | 46 | 38% |
| wifi | naive | 4 | 37.3 | 28.5 | 2.80 | 1.43 | 40 | 89% |
| wifi | naive | 16 | 25.4 | 38.4 | 3.02 | 1.33 | 38 | 82% |
| wifi | specmesh | 1 | 54.2 | 13.7 | 2.98 | 3.60 | 59 | 41% |
| wifi | specmesh | 4 | 43.2 | 25.9 | 3.71 | 6.01 | 84 | 85% |
| wifi | specmesh | 16 | 27.0 | 38.1 | 3.02 | 3.31 | 69 | 91% |
| 4g | plain | 1 | 11.8 | 84.5 | 1.00 | 0.00 | 57 | 25% |
| 4g | plain | 4 | 11.1 | 90.4 | 1.00 | 0.00 | 57 | 88% |
| 4g | plain | 16 | 10.3 | 97.4 | 1.00 | 0.00 | 57 | 97% |
| 4g | naive | 1 | 23.0 | 31.8 | 2.37 | 1.69 | 46 | 21% |
| 4g | naive | 4 | 22.3 | 46.6 | 2.80 | 1.43 | 40 | 66% |
| 4g | naive | 16 | 16.6 | 61.2 | 3.02 | 1.33 | 39 | 78% |
| 4g | specmesh | 1 | 30.0 | 22.5 | 3.37 | 5.28 | 72 | 21% |
| 4g | specmesh | 4 | 28.2 | 41.5 | 4.53 | 7.61 | 93 | 58% |
| 4g | specmesh | 16 | 17.0 | 56.1 | 3.94 | 5.26 | 77 | 72% |
| cross-region | plain | 1 | 9.5 | 105.3 | 1.00 | 0.00 | 57 | 20% |
| cross-region | plain | 4 | 9.4 | 106.1 | 1.00 | 0.00 | 57 | 78% |
| cross-region | plain | 16 | 8.7 | 113.7 | 1.00 | 0.00 | 57 | 96% |
| cross-region | naive | 1 | 19.1 | 38.7 | 2.37 | 1.69 | 46 | 17% |
| cross-region | naive | 4 | 19.0 | 56.1 | 2.80 | 1.43 | 40 | 55% |
| cross-region | naive | 16 | 13.7 | 71.2 | 3.02 | 1.33 | 39 | 74% |
| cross-region | specmesh | 1 | 25.4 | 25.6 | 3.56 | 6.11 | 79 | 17% |
| cross-region | specmesh | 4 | 24.2 | 46.8 | 4.61 | 7.68 | 93 | 50% |
| cross-region | specmesh | 16 | 16.0 | 60.1 | 4.34 | 6.09 | 82 | 74% |

Users served within p95 TPOT <= 60 ms (largest tested level):

| link | plain | naive | specmesh |
| --- | --- | --- | --- |
| wifi | 16 | 16 | 16 |
| 4g | 0 | 4 | 16 |
| cross-region | 0 | 4 | 4 |

