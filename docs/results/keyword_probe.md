# Keyword probe (tabular)

all-MiniLM-L6-v2 on the keyword string. KMeans fit on that cohort's training papers only. One-hot cluster id added to lag LightGBM. Five paired seeds. Primary metric AUC. This is the time-boxed tabular probe, not the descoped keyword-clustering stage.

## track_a

- k=20: AUC 0.7341 ± 0.0031, RMSLE 0.5165 ± 0.0021, paired vs lag AUC +0.0011 ± 0.0050, accepted=False
- k=50: AUC 0.7355 ± 0.0025, RMSLE 0.5182 ± 0.0024, paired vs lag AUC +0.0025 ± 0.0033, accepted=False

## track_a_mature

- k=20: AUC 0.7915 ± 0.0025, RMSLE 0.5336 ± 0.0009, paired vs lag AUC +0.0006 ± 0.0028, accepted=False
- k=50: AUC 0.7897 ± 0.0003, RMSLE 0.5351 ± 0.0021, paired vs lag AUC -0.0012 ± 0.0009, accepted=False

