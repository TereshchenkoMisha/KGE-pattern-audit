# Figure Captions

**Figure 1. Prediction error and paired improvement on FB15k-237.**
Frequency-only Ridge is compared with Ridge using frequency and four train-only
structural features. Targets are per-relation filtered test MRR averaged over
five KGE seeds. Both predictors use the same frozen five outer relation folds
over 223 eligible relation types, with inner alpha selection and fold-specific
standardization. Panel A reports unweighted out-of-fold MAE. Panel B reports
MAE_baseline − MAE_pattern and paired percentile 95% intervals from 10,000
relation-level bootstrap resamples (seed 0), conditional on the saved OOF
predictions. TransE and RotatE are exploratory reruns: their initial test outcomes
predated the complete protocol freeze, although the plotted reruns were performed
after it.

**Figure 2. Observed versus out-of-fold predicted relation MRR.**
Each panel contains 223 relation types for one KGE model on FB15k-237. Each
relation receives one held-out prediction from the frequency baseline and one
from the pattern model. The observed target is mean filtered test MRR across
five seeds. The dashed line is y=x. Predictions are not clipped to [0,1].
TransE and RotatE retain exploratory status.

**Figure 3. Leave-one-feature-out ablations.**
Cells show MAE_without_feature − MAE_full_pattern_model on the same 223
FB15k-237 relation types and frozen outer folds. Positive values indicate worse
prediction after removal. Each reduced model retunes alpha inside its outer
training fold. These are point differences; they are not the baseline-relative
bootstrap intervals in the ablation CSV. TransE and RotatE are exploratory.

**WN18RR table.** Train-only relation measurements, support, test-query counts,
and filtered test MRR mean and sample standard deviation over three seeds for
each of four KGE models (44 relation/model rows). Leave-one-relation-out Ridge
results cover 11 relation types and are descriptive.
