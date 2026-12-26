# Training results of run_few_shot_6_9_12_run7_current

| head | best epoch | best selection score | parameters |
|---|---|---|---|
| fsdiff | 15 | 0.6171 | 2962279 |

## fsdiff by epoch

| epoch | train_pooled_signed_dice | val_selection_score | val_shuffled_selection_score | val_ellipse_selection_score | selection_score | lr |
|---|---|---|---|---|---|---|
| 1 | 0.07383 | 0.08373 | 0.03161 | 0.09443 | 0.08373 | 0.0001501 |
| 2 | 0.1554 | 0.1987 | 0.1221 | 0.2262 | 0.1987 | 0.0003 |
| 3 | 0.2111 | 0.3254 | 0.2067 | 0.3551 | 0.3254 | 0.0002977 |
| 4 | 0.2371 | 0.4042 | 0.2525 | 0.4252 | 0.4042 | 0.000291 |
| 5 | 0.2639 | 0.4547 | 0.2938 | 0.4652 | 0.4547 | 0.0002799 |
| 6 | 0.2939 | 0.4726 | 0.2912 | 0.4799 | 0.4726 | 0.0002649 |
| 7 | 0.312 | 0.5078 | 0.2964 | 0.5142 | 0.5078 | 0.0002464 |
| 8 | 0.3255 | 0.5388 | 0.2984 | 0.5523 | 0.5388 | 0.000225 |
| 9 | 0.3514 | 0.5484 | 0.3056 | 0.5609 | 0.5484 | 0.0002013 |
| 10 | 0.3572 | 0.5594 | 0.3094 | 0.5729 | 0.5594 | 0.000176 |
| 11 | 0.3825 | 0.5919 | 0.3406 | 0.5947 | 0.5919 | 0.00015 |
| 12 | 0.3803 | 0.5984 | 0.3357 | 0.5995 | 0.5984 | 0.000124 |
| 13 | 0.4137 | 0.61 | 0.3497 | 0.6078 | 0.61 | 9.87e-05 |
| 14 | 0.415 | 0.6159 | 0.3548 | 0.6128 | 0.6159 | 7.5e-05 |
| 15 | 0.434 | 0.6171 | 0.3535 | 0.6155 | 0.6171 | 5.358e-05 |
| 16 | 0.4257 | 0.6152 | 0.3515 | 0.6156 | 0.6152 | 3.509e-05 |
| 17 | 0.4416 | 0.6093 | 0.3552 | 0.6129 | 0.6093 | 2.01e-05 |
| 18 | 0.426 | 0.6041 | 0.3527 | 0.6078 | 0.6041 | 9.046e-06 |
| 19 | 0.4516 | 0.6039 | 0.3534 | 0.6069 | 0.6039 | 2.279e-06 |
| 20 | 0.4347 | 0.6063 | 0.3547 | 0.609 | 0.6063 | 0 |

## End of train.log (last 40 lines)

```
[epoch 18 episode 1100] n=22 level=family fsdiff=0.8950
[epoch 18 episode 1200] n=14 level=any fsdiff=0.8952
[epoch 18 episode 1300] n=5 level=fine fsdiff=0.8958
[epoch 18 episode 1400] n=5 level=fine fsdiff=0.8975
[epoch 18 episode 1500] n=40 level=fine fsdiff=0.8970
[epoch 18 episode 1600] n=37 level=family fsdiff=0.8974
[epoch 18 episode 1700] n=21 level=family fsdiff=0.8957
[epoch 18 episode 1800] n=2 level=any fsdiff=0.8960
[epoch 18 episode 1900] n=47 level=compartment fsdiff=0.8945
[epoch 18 episode 2000] n=4 level=compartment fsdiff=0.8941
[epoch 19] fsdiff: train_dice=0.4515821762694434 val=0.6039132797498543 val_ellipse=0.6068585254703075
[epoch 19 episode 1] n=5 level=family fsdiff=0.6921
[epoch 19 episode 100] n=45 level=compartment fsdiff=0.8866
[epoch 19 episode 200] n=18 level=compartment fsdiff=0.8988
[epoch 19 episode 300] n=1 level=fine fsdiff=0.9088
[epoch 19 episode 400] n=8 level=any fsdiff=0.9073
[epoch 19 episode 500] n=22 level=family fsdiff=0.9048
[epoch 19 episode 600] n=4 level=compartment fsdiff=0.9056
[epoch 19 episode 700] n=48 level=fine fsdiff=0.9019
[epoch 19 episode 800] n=8 level=fine fsdiff=0.8982
[epoch 19 episode 900] n=63 level=fine fsdiff=0.8998
[epoch 19 episode 1000] n=4 level=fine fsdiff=0.9016
[epoch 19 episode 1100] n=27 level=family fsdiff=0.8987
[epoch 19 episode 1200] n=20 level=compartment fsdiff=0.8972
[epoch 19 episode 1300] n=6 level=family fsdiff=0.8977
[epoch 19 episode 1400] n=5 level=fine fsdiff=0.8961
[epoch 19 episode 1500] n=32 level=fine fsdiff=0.8954
[epoch 19 episode 1600] n=10 level=family fsdiff=0.8954
[epoch 19 episode 1700] n=16 level=family fsdiff=0.8959
[epoch 19 episode 1800] n=3 level=compartment fsdiff=0.8956
[epoch 19 episode 1900] n=2 level=family fsdiff=0.8952
[epoch 19 episode 2000] n=2 level=any fsdiff=0.8965
[epoch 20] fsdiff: train_dice=0.4346739589324985 val=0.6062864051687772 val_ellipse=0.6090212421390216
{
 "fsdiff": {
  "best_epoch": 15,
  "best_score": 0.6170661667089355,
  "parameters": 2962279
 }
}
```
