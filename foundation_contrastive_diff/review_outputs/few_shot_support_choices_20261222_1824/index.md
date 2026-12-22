# Which supports the ICU support-selection test chose

Setting: the test of `support_selection_work` rebuilt exactly (every strategy's support sets have the sha256 stored with its scores). Head r7_fsdiff at its fixed threshold 0.1 (support-free map r7_fsdiff_n0 at 0.05); union labels of the 5 clinicians as supports; 10 draws per query and n, each choosing within the same random 80% of the other patient groups' pairs. Pooled F1 = region counts pooled over the queries, one-to-many F1 per clinician, mean of clinicians and draws; per-pair F1 = the same for one pair. Label share = appearing / (appearing + resolving) area of the union labels.

## Direction carried by the chosen sets

| strategy | gap n1 | gap n4 | gap n16 | F1 n1 | F1 n4 | F1 n16 |
|---|---|---|---|---|---|---|
| random | 0.419 | 0.346 | 0.322 | 0.433 | 0.465 | 0.479 |
| direction:n0 | 0.296 | 0.295 | 0.293 | 0.486 | 0.486 | 0.485 |
| direction:cls | 0.276 | 0.267 | 0.275 | 0.458 | 0.477 | 0.474 |
| matched:true | 0.008 | 0.008 | 0.019 | 0.494 | 0.512 | 0.495 |
| mismatched:true | 0.827 | 0.825 | 0.770 | 0.313 | 0.302 | 0.417 |

![F1 against the direction gap](direction_gap.png)

## By the query's own direction

Set share = mean label share of the chosen supports (direction:n0 n1 / random n16). Bins: no marks; only resolved (share 0); mostly resolved (< 1/3); mixed (1/3 to 2/3); mostly new (> 2/3); only new (1).

| direction | queries | own share | estimate | set share rule / random | no supports | random n1 | random n16 | direction:n0 n1 | direction:n0 n16 | matched:true n1 | matched:true n16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| only resolved | 6 | 0.00 | 0.09 | 0.08 / 0.59 | 0.507 | 0.424 | 0.564 | 0.678 | 0.545 | 0.741 | 0.542 |
| mostly resolved | 26 | 0.16 | 0.47 | 0.47 / 0.58 | 0.291 | 0.378 | 0.457 | 0.409 | 0.470 | 0.411 | 0.469 |
| mixed | 19 | 0.48 | 0.53 | 0.53 / 0.57 | 0.326 | 0.407 | 0.482 | 0.455 | 0.474 | 0.410 | 0.452 |
| mostly new | 29 | 0.83 | 0.65 | 0.65 / 0.58 | 0.359 | 0.454 | 0.464 | 0.471 | 0.444 | 0.500 | 0.450 |
| only new | 20 | 1.00 | 0.82 | 0.82 / 0.57 | 0.493 | 0.503 | 0.505 | 0.609 | 0.559 | 0.686 | 0.661 |

## Most chosen supports at n = 1

**direction:n0**: 80 distinct supports in 1000 picks; the five most chosen take 25%. Distinct supports at n1: 80, n4: 100, n16: 100.

| support | patient | label share | marked area | chosen | queries |
|---|---|---|---|---|---|
| pair91 | DD | 0.98 | 18.3% | 75 | 11 |
| pair93 | F | 0.95 | 21.2% | 58 | 10 |
| pair47 | C_G | 0.97 | 24.7% | 43 | 11 |
| pair87 | C_H | 0.05 | 15.5% | 43 | 5 |
| pair58 | C_S | 0.61 | 21.2% | 32 | 4 |
| pair19 | C_E | 0.00 | 6.6% | 30 | 11 |
| pair45 | D | 0.00 | 8.3% | 29 | 10 |
| pair17 | E | 0.06 | 14.5% | 25 | 3 |
| pair18 | I | 0.84 | 20.3% | 25 | 4 |
| pair13 | DD | 0.49 | 17.9% | 24 | 3 |

**direction:cls**: 86 distinct supports in 1000 picks; the five most chosen take 18%. Distinct supports at n1: 86, n4: 100, n16: 100.

| support | patient | label share | marked area | chosen | queries |
|---|---|---|---|---|---|
| pair86 | C_A | 0.15 | 9.2% | 48 | 7 |
| pair18 | I | 0.84 | 20.3% | 42 | 6 |
| pair43 | 11 | 1.00 | 16.3% | 37 | 7 |
| pair91 | DD | 0.98 | 18.3% | 27 | 7 |
| pair22 | C_B | 0.68 | 15.1% | 26 | 7 |
| pair49 | 32 | 0.41 | 10.1% | 25 | 6 |
| pair1 | 4 | 0.20 | 14.5% | 24 | 6 |
| pair59 | 28 | 0.16 | 10.2% | 24 | 3 |
| pair20 | C_R | 0.16 | 20.5% | 23 | 3 |
| pair72 | 10 | 0.09 | 25.9% | 22 | 5 |

**matched:true**: 92 distinct supports in 1000 picks; the five most chosen take 12%. Distinct supports at n1: 92, n4: 100, n16: 100.

| support | patient | label share | marked area | chosen | queries |
|---|---|---|---|---|---|
| pair59 | 28 | 0.16 | 10.2% | 28 | 6 |
| pair35 | C_O | 0.42 | 3.3% | 27 | 3 |
| pair27 | 2 | 0.77 | 21.0% | 22 | 4 |
| pair84 | AA | 0.87 | 5.9% | 21 | 3 |
| pair5 | A | 0.31 | 20.3% | 20 | 3 |
| pair97 | p2 | 0.17 | 17.2% | 20 | 2 |
| pair13 | DD | 0.49 | 17.9% | 18 | 4 |
| pair22 | C_B | 0.68 | 15.1% | 18 | 4 |
| pair38 | C_D | 0.68 | 10.2% | 18 | 3 |
| pair37 | J | 0.68 | 17.4% | 17 | 4 |

**random**: 100 distinct supports in 1000 picks; the five most chosen take 8%. Distinct supports at n1: 100, n4: 100, n16: 100.

| support | patient | label share | marked area | chosen | queries |
|---|---|---|---|---|---|
| pair51 | 5 | 0.00 | 10.6% | 19 | 16 |
| pair72 | 10 | 0.09 | 25.9% | 16 | 16 |
| pair5 | A | 0.31 | 20.3% | 15 | 14 |
| pair57 | C_J | 0.71 | 18.9% | 15 | 14 |
| pair62 | 8 | 1.00 | 6.2% | 15 | 15 |
| pair67 | 21 | 0.90 | 15.1% | 15 | 15 |
| pair77 | 26 | 0.86 | 12.9% | 15 | 13 |
| pair1 | 4 | 0.20 | 14.5% | 14 | 13 |
| pair30 | C_T | 0.28 | 11.8% | 14 | 12 |
| pair36 | 26 | 0.38 | 10.2% | 14 | 12 |

## Per query

direction:n0 n1 support: the chosen pair of each draw (count of draws); per-pair F1 is the mean of the draws. Sorted by the gain of direction:n0 n1 over random n16.

| query | direction | own share | estimate | chosen support (label share) | no supports | random n1 | direction:n0 n1 | random n16 | direction:n0 n16 |
|---|---|---|---|---|---|---|---|---|---|
| pair54 | only new | 1.00 | 0.88 | pair34 x8 (0.89), pair74 x1 (0.87), pair2 x1 (0.87) | 0.00 | 0.20 | 0.77 | 0.06 | 0.40 |
| pair69 | only new | 1.00 | 0.97 | pair47 x9 (0.97), pair91 x1 (0.98) | 0.65 | 0.57 | 0.97 | 0.49 | 0.61 |
| pair56 | only resolved | 0.00 | 0.40 | pair88 x8 (0.40), pair36 x1 (0.38), pair49 x1 (0.41) | 0.40 | 0.39 | 0.93 | 0.50 | 0.52 |
| pair6 | mixed | 0.35 | 0.96 | pair93 x9 (0.95), pair47 x1 (0.97) | 0.20 | 0.48 | 0.84 | 0.52 | 0.49 |
| pair90 | only new | 1.00 | 0.98 | pair91 x8 (0.98), pair44 x1 (1.00), pair93 x1 (0.95) | 0.13 | 0.44 | 0.52 | 0.20 | 0.41 |
| pair32 | only new | 1.00 | 0.90 | pair67 x8 (0.90), pair34 x1 (0.89), pair26 x1 (0.92) | 0.10 | 0.33 | 0.81 | 0.50 | 0.51 |
| pair100 | only new | 1.00 | 0.97 | pair47 x6 (0.97), pair93 x3 (0.95), pair91 x1 (0.98) | 0.26 | 0.28 | 0.56 | 0.26 | 0.45 |
| pair93 | mostly new | 0.95 | 0.90 | pair67 x6 (0.90), pair34 x4 (0.89) | 0.67 | 0.61 | 0.83 | 0.58 | 0.55 |
| pair26 | mostly new | 0.92 | 0.99 | pair80 x3 (1.00), pair100 x2 (1.00), pair42 x1 (1.00), pair62 x1 (1.00), pair64 x1 (1.00), pair52 x1 (1.00), pair69 x1 (1.00) | 0.63 | 0.60 | 0.84 | 0.60 | 0.59 |
| pair45 | only resolved | 0.00 | 0.01 | pair85 x4 (0.00), pair83 x3 (0.00), pair19 x2 (0.00), pair56 x1 (0.00) | 0.57 | 0.33 | 0.78 | 0.54 | 0.55 |
| pair20 | mostly resolved | 0.16 | 0.07 | pair17 x10 (0.06) | 0.41 | 0.56 | 0.75 | 0.55 | 0.55 |
| pair13 | mixed | 0.49 | 0.06 | pair39 x10 (0.05) | 0.50 | 0.68 | 0.93 | 0.74 | 0.69 |
| pair8 | mostly new | 0.87 | 0.98 | pair91 x8 (0.98), pair44 x1 (1.00), pair40 x1 (1.00) | 0.93 | 0.83 | 0.93 | 0.75 | 0.92 |
| pair75 | mostly resolved | 0.09 | 0.01 | pair19 x4 (0.00), pair45 x3 (0.00), pair83 x1 (0.00), pair56 x1 (0.00), pair51 x1 (0.00) | 0.43 | 0.36 | 0.55 | 0.37 | 0.39 |
| pair11 | mostly new | 0.74 | 0.79 | pair29 x8 (0.78), pair27 x2 (0.77) | 0.00 | 0.29 | 0.46 | 0.30 | 0.29 |
| pair33 | mixed | 0.63 | 0.99 | pair91 x8 (0.98), pair42 x1 (1.00), pair66 x1 (1.00) | 0.41 | 0.33 | 0.50 | 0.33 | 0.43 |
| pair62 | only new | 1.00 | 0.50 | pair13 x9 (0.49), pair21 x1 (0.52) | 0.00 | 0.17 | 0.45 | 0.28 | 0.35 |
| pair43 | only new | 1.00 | 0.97 | pair47 x10 (0.97) | 0.50 | 0.43 | 0.60 | 0.44 | 0.52 |
| pair29 | mostly new | 0.78 | 0.99 | pair91 x8 (0.98), pair24 x1 (1.00), pair90 x1 (1.00) | 0.36 | 0.68 | 0.84 | 0.70 | 0.89 |
| pair80 | only new | 1.00 | 0.98 | pair91 x7 (0.98), pair47 x3 (0.97) | 0.36 | 0.36 | 0.53 | 0.40 | 0.49 |
| pair51 | only resolved | 0.00 | 0.03 | pair87 x10 (0.05) | 0.40 | 0.44 | 0.63 | 0.51 | 0.47 |
| pair3 | mostly resolved | 0.25 | 0.88 | pair34 x8 (0.89), pair2 x2 (0.87) | 0.06 | 0.17 | 0.24 | 0.12 | 0.21 |
| pair24 | only new | 1.00 | 0.99 | pair91 x8 (0.98), pair54 x1 (1.00), pair62 x1 (1.00) | 1.00 | 0.32 | 0.45 | 0.34 | 0.55 |
| pair63 | only new | 1.00 | 1.00 | pair80 x2 (1.00), pair66 x2 (1.00), pair96 x1 (1.00), pair42 x1 (1.00), pair62 x1 (1.00), pair53 x1 (1.00), pair54 x1 (1.00), pair44 x1 (1.00) | 0.56 | 0.55 | 0.67 | 0.56 | 0.57 |
| pair18 | mostly new | 0.84 | 0.13 | pair61 x9 (0.13), pair86 x1 (0.15) | 0.29 | 0.45 | 0.58 | 0.48 | 0.44 |
| pair41 | mixed | 0.58 | 0.23 | pair46 x8 (0.23), pair65 x2 (0.21) | 0.51 | 0.28 | 0.54 | 0.44 | 0.43 |
| pair70 | mostly new | 0.75 | 0.54 | pair10 x5 (0.53), pair81 x4 (0.55), pair21 x1 (0.52) | 0.65 | 0.64 | 0.64 | 0.55 | 0.49 |
| pair87 | mostly resolved | 0.05 | 0.59 | pair58 x10 (0.61) | 0.62 | 0.42 | 0.64 | 0.56 | 0.59 |
| pair73 | mostly resolved | 0.08 | 0.00 | pair19 x4 (0.00), pair83 x3 (0.00), pair56 x2 (0.00), pair51 x1 (0.00) | 0.40 | 0.40 | 0.38 | 0.30 | 0.51 |
| pair37 | mostly new | 0.68 | 0.92 | pair26 x9 (0.92), pair55 x1 (0.93) | 0.20 | 0.14 | 0.27 | 0.20 | 0.21 |
| pair2 | mostly new | 0.87 | 0.03 | pair87 x7 (0.05), pair39 x3 (0.05) | 0.08 | 0.52 | 0.59 | 0.53 | 0.55 |
| pair67 | mostly new | 0.90 | 0.92 | pair26 x9 (0.92), pair55 x1 (0.93) | 0.44 | 0.47 | 0.56 | 0.51 | 0.61 |
| pair7 | mostly resolved | 0.31 | 0.01 | pair83 x3 (0.00), pair51 x3 (0.00), pair19 x2 (0.00), pair45 x1 (0.00), pair85 x1 (0.00) | 0.67 | 0.31 | 0.57 | 0.52 | 0.44 |
| pair88 | mixed | 0.40 | 0.00 | pair85 x3 (0.00), pair83 x2 (0.00), pair19 x2 (0.00), pair51 x1 (0.00), pair56 x1 (0.00), pair45 x1 (0.00) | 0.80 | 0.73 | 0.80 | 0.75 | 0.78 |
| pair85 | only resolved | 0.00 | 0.07 | pair17 x8 (0.06), pair9 x1 (0.06), pair39 x1 (0.05) | 0.44 | 0.40 | 0.58 | 0.53 | 0.53 |
| pair19 | only resolved | 0.00 | 0.01 | pair45 x4 (0.00), pair56 x4 (0.00), pair83 x2 (0.00) | 0.49 | 0.44 | 0.62 | 0.58 | 0.61 |
| pair9 | mostly resolved | 0.06 | 0.04 | pair87 x9 (0.05), pair39 x1 (0.05) | 0.57 | 0.62 | 0.82 | 0.78 | 0.85 |
| pair21 | mixed | 0.52 | 0.19 | pair16 x7 (0.20), pair1 x2 (0.20), pair82 x1 (0.18) | 0.00 | 0.47 | 0.59 | 0.56 | 0.55 |
| pair22 | mostly new | 0.68 | 0.97 | pair91 x9 (0.98), pair47 x1 (0.97) | 0.63 | 0.52 | 0.65 | 0.62 | 0.75 |
| pair25 | mostly resolved | 0.17 | 0.01 | pair19 x4 (0.00), pair85 x3 (0.00), pair51 x2 (0.00), pair83 x1 (0.00) | 0.00 | 0.45 | 0.64 | 0.61 | 0.61 |
| pair82 | mostly resolved | 0.18 | 0.99 | pair15 x4 (1.00), pair100 x2 (1.00), pair69 x1 (1.00), pair63 x1 (1.00), pair42 x1 (1.00), pair96 x1 (1.00) | 0.24 | 0.31 | 0.29 | 0.28 | 0.30 |
| pair40 | only new | 1.00 | 0.32 | pair5 x9 (0.31), pair4 x1 (0.34) | 0.37 | 0.40 | 0.38 | 0.37 | 0.24 |
| pair52 | only new | 1.00 | 0.99 | pair53 x2 (1.00), pair64 x2 (1.00), pair15 x1 (1.00), pair40 x1 (1.00), pair80 x1 (1.00), pair44 x1 (1.00), pair96 x1 (1.00), pair28 x1 (1.00) | 0.62 | 0.46 | 0.81 | 0.80 | 0.76 |
| pair81 | mixed | 0.55 | 0.90 | pair95 x9 (0.91), pair34 x1 (0.89) | 0.27 | 0.48 | 0.72 | 0.71 | 0.58 |
| pair74 | mostly new | 0.87 | 0.94 | pair55 x6 (0.93), pair26 x4 (0.92) | 0.56 | 0.47 | 0.56 | 0.56 | 0.55 |
| pair96 | only new | 1.00 | 1.00 | pair24 x3 (1.00), pair90 x1 (1.00), pair62 x1 (1.00), pair32 x1 (1.00), pair64 x1 (1.00), pair43 x1 (1.00), pair53 x1 (1.00), pair15 x1 (1.00) | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 |
| pair14 | mostly resolved | 0.09 | 0.54 | pair81 x9 (0.55), pair10 x1 (0.53) | 0.27 | 0.24 | 0.24 | 0.24 | 0.24 |
| pair4 | mixed | 0.34 | 0.02 | pair45 x4 (0.00), pair19 x2 (0.00), pair56 x2 (0.00), pair51 x1 (0.00), pair83 x1 (0.00) | 0.60 | 0.66 | 0.64 | 0.65 | 0.59 |
| pair95 | mostly new | 0.91 | 0.00 | pair45 x4 (0.00), pair51 x3 (0.00), pair19 x1 (0.00), pair56 x1 (0.00), pair83 x1 (0.00) | 0.07 | 0.31 | 0.06 | 0.07 | 0.07 |
| pair34 | mostly new | 0.89 | 0.22 | pair1 x8 (0.20), pair16 x1 (0.20), pair46 x1 (0.23) | 0.45 | 0.41 | 0.43 | 0.44 | 0.42 |
| pair78 | mixed | 0.46 | 0.51 | pair13 x8 (0.49), pair21 x2 (0.52) | 0.31 | 0.25 | 0.28 | 0.29 | 0.30 |
| pair12 | mostly new | 0.86 | 0.96 | pair93 x9 (0.95), pair47 x1 (0.97) | 0.13 | 0.15 | 0.24 | 0.25 | 0.25 |
| pair89 | mixed | 0.48 | 0.86 | pair12 x8 (0.86), pair94 x1 (0.85), pair8 x1 (0.87) | 0.20 | 0.12 | 0.14 | 0.16 | 0.18 |
| pair49 | mixed | 0.41 | 0.67 | pair37 x7 (0.68), pair22 x2 (0.68), pair60 x1 (0.66) | 0.29 | 0.21 | 0.47 | 0.49 | 0.55 |
| pair28 | only new | 1.00 | 1.00 | pair64 x3 (1.00), pair62 x2 (1.00), pair66 x1 (1.00), pair15 x1 (1.00), pair69 x1 (1.00), pair54 x1 (1.00), pair63 x1 (1.00) | 1.00 | 0.85 | 0.98 | 1.00 | 0.93 |
| pair55 | mostly new | 0.93 | 0.61 | pair58 x7 (0.61), pair33 x3 (0.63) | 0.47 | 0.33 | 0.33 | 0.36 | 0.34 |
| pair53 | only new | 1.00 | 1.00 | pair96 x3 (1.00), pair40 x2 (1.00), pair90 x1 (1.00), pair62 x1 (1.00), pair66 x1 (1.00), pair54 x1 (1.00), pair100 x1 (1.00) | 0.70 | 0.77 | 0.85 | 0.88 | 0.95 |
| pair35 | mixed | 0.42 | 0.52 | pair21 x8 (0.52), pair10 x2 (0.53) | 0.13 | 0.13 | 0.13 | 0.17 | 0.15 |
| pair60 | mixed | 0.66 | 0.84 | pair18 x7 (0.84), pair98 x3 (0.83) | 0.13 | 0.24 | 0.25 | 0.29 | 0.35 |
| pair98 | mostly new | 0.83 | 0.66 | pair60 x8 (0.66), pair37 x2 (0.68) | 0.17 | 0.13 | 0.06 | 0.10 | 0.10 |
| pair10 | mixed | 0.53 | 0.96 | pair47 x7 (0.97), pair93 x3 (0.95) | 0.62 | 0.60 | 0.56 | 0.60 | 0.58 |
| pair16 | mostly resolved | 0.20 | 0.02 | pair87 x8 (0.05), pair51 x2 (0.00) | 0.39 | 0.33 | 0.46 | 0.50 | 0.42 |
| pair39 | mostly resolved | 0.05 | 0.00 | pair19 x3 (0.00), pair56 x3 (0.00), pair45 x2 (0.00), pair85 x1 (0.00), pair83 x1 (0.00) | 0.58 | 0.69 | 0.72 | 0.76 | 0.78 |
| pair15 | only new | 1.00 | 1.00 | pair32 x2 (1.00), pair96 x2 (1.00), pair44 x1 (1.00), pair80 x1 (1.00), pair43 x1 (1.00), pair28 x1 (1.00), pair42 x1 (1.00), pair69 x1 (1.00) | 0.78 | 0.97 | 0.95 | 1.00 | 1.00 |
| pair86 | mostly resolved | 0.15 | 0.95 | pair93 x7 (0.95), pair47 x2 (0.97), pair55 x1 (0.93) | 0.33 | 0.30 | 0.33 | 0.37 | 0.31 |
| pair46 | mostly resolved | 0.23 | 0.50 | pair13 x7 (0.49), pair21 x3 (0.52) | 0.00 | 0.18 | 0.29 | 0.34 | 0.42 |
| pair97 | mostly resolved | 0.17 | 0.62 | pair58 x7 (0.61), pair33 x3 (0.63) | 0.00 | 0.32 | 0.32 | 0.37 | 0.43 |
| pair94 | mostly new | 0.85 | 0.84 | pair18 x8 (0.84), pair98 x2 (0.83) | 0.00 | 0.43 | 0.33 | 0.38 | 0.41 |
| pair27 | mostly new | 0.77 | 0.99 | pair100 x1 (1.00), pair42 x1 (1.00), pair53 x1 (1.00), pair63 x1 (1.00), pair64 x1 (1.00), pair69 x1 (1.00), pair32 x1 (1.00), pair90 x1 (1.00), pair15 x1 (1.00), pair54 x1 (1.00) | 0.57 | 0.52 | 0.58 | 0.64 | 0.61 |
| pair71 | mostly new | 0.87 | 0.75 | pair70 x6 (0.75), pair50 x4 (0.75) | 0.49 | 0.65 | 0.73 | 0.79 | 0.76 |
| pair38 | mostly new | 0.68 | 0.25 | pair3 x6 (0.25), pair46 x4 (0.23) | 0.47 | 0.38 | 0.25 | 0.31 | 0.26 |
| pair50 | mostly new | 0.75 | 0.97 | pair91 x9 (0.98), pair40 x1 (1.00) | 0.20 | 0.36 | 0.39 | 0.45 | 0.39 |
| pair1 | mostly resolved | 0.20 | 0.31 | pair5 x10 (0.31) | 0.22 | 0.33 | 0.42 | 0.48 | 0.52 |
| pair42 | only new | 1.00 | 0.61 | pair58 x8 (0.61), pair33 x2 (0.63) | 0.31 | 0.20 | 0.23 | 0.29 | 0.29 |
| pair57 | mostly new | 0.71 | 0.42 | pair35 x8 (0.42), pair49 x2 (0.41) | 0.00 | 0.21 | 0.16 | 0.23 | 0.21 |
| pair83 | only resolved | 0.00 | 0.00 | pair45 x6 (0.00), pair85 x4 (0.00) | 0.93 | 0.67 | 0.72 | 0.78 | 0.62 |
| pair61 | mostly resolved | 0.13 | 0.81 | pair98 x7 (0.83), pair29 x3 (0.78) | 0.10 | 0.26 | 0.26 | 0.34 | 0.28 |
| pair68 | mostly new | 0.68 | 0.94 | pair93 x8 (0.95), pair55 x1 (0.93), pair26 x1 (0.92) | 0.15 | 0.28 | 0.20 | 0.30 | 0.25 |
| pair72 | mostly resolved | 0.09 | 0.40 | pair88 x9 (0.40), pair35 x1 (0.42) | 0.15 | 0.26 | 0.22 | 0.33 | 0.31 |
| pair99 | mostly new | 0.76 | 0.07 | pair17 x7 (0.06), pair39 x2 (0.05), pair9 x1 (0.06) | 0.00 | 0.12 | 0.00 | 0.11 | 0.00 |
| pair92 | mostly resolved | 0.32 | 0.82 | pair98 x8 (0.83), pair18 x2 (0.84) | 0.06 | 0.34 | 0.35 | 0.46 | 0.45 |
| pair64 | only new | 1.00 | 0.99 | pair91 x8 (0.98), pair52 x1 (1.00), pair69 x1 (1.00) | 0.50 | 0.77 | 0.78 | 0.90 | 0.82 |
| pair31 | mostly resolved | 0.08 | 0.04 | pair87 x9 (0.05), pair39 x1 (0.05) | 0.62 | 0.47 | 0.50 | 0.64 | 0.69 |
| pair17 | mostly resolved | 0.06 | 0.75 | pair50 x7 (0.75), pair70 x2 (0.75), pair11 x1 (0.74) | 0.07 | 0.20 | 0.23 | 0.38 | 0.22 |
| pair76 | mostly resolved | 0.16 | 0.65 | pair60 x7 (0.66), pair33 x2 (0.63), pair38 x1 (0.68) | 0.22 | 0.39 | 0.38 | 0.55 | 0.56 |
| pair65 | mostly resolved | 0.21 | 0.44 | pair23 x9 (0.43), pair78 x1 (0.46) | 0.26 | 0.20 | 0.17 | 0.33 | 0.38 |
| pair23 | mixed | 0.43 | 0.95 | pair93 x9 (0.95), pair47 x1 (0.97) | 0.00 | 0.55 | 0.43 | 0.59 | 0.48 |
| pair48 | mixed | 0.47 | 0.84 | pair18 x8 (0.84), pair94 x2 (0.85) | 0.23 | 0.36 | 0.27 | 0.44 | 0.36 |
| pair77 | mostly new | 0.86 | 0.85 | pair94 x9 (0.85), pair12 x1 (0.86) | 0.07 | 0.42 | 0.27 | 0.45 | 0.28 |
| pair58 | mixed | 0.61 | 0.35 | pair6 x10 (0.35) | 0.41 | 0.32 | 0.31 | 0.49 | 0.54 |
| pair91 | mostly new | 0.98 | 1.00 | pair53 x3 (1.00), pair69 x2 (1.00), pair100 x1 (1.00), pair54 x1 (1.00), pair44 x1 (1.00), pair66 x1 (1.00), pair96 x1 (1.00) | 0.37 | 0.71 | 0.76 | 0.94 | 0.95 |
| pair79 | mixed | 0.48 | 0.02 | pair19 x3 (0.00), pair56 x3 (0.00), pair83 x2 (0.00), pair85 x2 (0.00) | 0.27 | 0.41 | 0.25 | 0.44 | 0.34 |
| pair36 | mixed | 0.38 | 0.16 | pair25 x9 (0.17), pair76 x1 (0.16) | 0.31 | 0.25 | 0.21 | 0.41 | 0.42 |
| pair30 | mostly resolved | 0.28 | 0.93 | pair55 x9 (0.93), pair93 x1 (0.95) | 0.27 | 0.59 | 0.54 | 0.77 | 0.69 |
| pair66 | only new | 1.00 | 0.35 | pair6 x8 (0.35), pair4 x2 (0.34) | 0.35 | 0.40 | 0.08 | 0.34 | 0.32 |
| pair47 | mostly new | 0.97 | 0.00 | pair51 x3 (0.00), pair56 x2 (0.00), pair45 x2 (0.00), pair85 x2 (0.00), pair83 x1 (0.00) | 0.13 | 0.36 | 0.13 | 0.45 | 0.13 |
| pair59 | mostly resolved | 0.16 | 0.89 | pair67 x9 (0.90), pair2 x1 (0.87) | 0.20 | 0.20 | 0.01 | 0.35 | 0.34 |
| pair84 | mostly new | 0.87 | 0.17 | pair97 x8 (0.17), pair25 x1 (0.17), pair82 x1 (0.18) | 0.45 | 0.68 | 0.21 | 0.57 | 0.51 |
| pair5 | mostly resolved | 0.31 | 0.95 | pair93 x8 (0.95), pair47 x2 (0.97) | 0.15 | 0.41 | 0.15 | 0.58 | 0.31 |
| pair44 | only new | 1.00 | 0.02 | pair19 x3 (0.00), pair51 x2 (0.00), pair45 x2 (0.00), pair56 x2 (0.00), pair85 x1 (0.00) | 0.00 | 0.39 | 0.00 | 0.47 | 0.51 |

## Panels

Draw 0 maps re-scored: 24/24 region counts equal to the cached scores.

- pair54 (gain, +0.72): ![pair54](panels/pair54.png)
- pair69 (gain, +0.48): ![pair69](panels/pair69.png)
- pair56 (gain, +0.44): ![pair56](panels/pair56.png)
- pair6 (gain, +0.32): ![pair6](panels/pair6.png)
- pair44 (loss, -0.47): ![pair44](panels/pair44.png)
- pair5 (loss, -0.43): ![pair5](panels/pair5.png)
- pair84 (loss, -0.35): ![pair84](panels/pair84.png)
- pair59 (loss, -0.34): ![pair59](panels/pair59.png)
