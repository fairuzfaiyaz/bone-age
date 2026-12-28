# Predicting bone age from hand X-rays

## Summary

A neural network trained on one 4 GB home graphics card predicts bone age from a child's hand X-ray with an average error of **6.30 months** (95% interval 6.00 to 6.60). Always guessing the average bone age gives an error of 34.0 months. Both are measured on 1,425 X-rays that played no part in training or in choosing the model.

The clearest finding is how much the child's sex matters. Hiding that one yes/no input from the same network raises the error to 8.23 months, a difference of 1.93 months (95% interval 1.63 to 2.22).

## Why bone age matters

Bone age describes how mature a child's skeleton is, judged from an X-ray of the left hand. Doctors compare it with the child's real age to help spot growth disorders. Girls' bones mature earlier than boys', so the same X-ray can mean a different bone age depending on sex.

This project asks two questions: how accurate a model can be when trained on ordinary home hardware, and which choices make the difference.

## Data

The X-rays come from the [RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017), downloaded from the [Kaggle copy](https://www.kaggle.com/datasets/kmader/rsna-bone-age). Its 12,611 labeled images were taken at two US children's hospitals. The labels are the bone ages in the original clinical radiology reports [1].

- **Checks:** every image was readable, no label was missing and no two files were identical.
- **Boys and girls:** 6,833 X-rays of boys (mean bone age 135 months) and 5,778 of girls (118 months).
- **Split:** 11,186 images for training and 1,425 held out for validation, with the same mix of sex and bone age in both. The Kaggle copy has no labels for the challenge's own test images, so they weren't used.
- **Outside test:** RSNA's separate validation set of 1,425 X-rays, downloaded from its challenge page. It shares no ids and no identical files with the training data. It was scored once, after the final model was chosen.

The [step 1 notebook](../01-data-and-baseline.ipynb) shows all of this with charts.

## Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pipeline-dark.svg">
  <img src="figures/pipeline-light.svg" width="100%" alt="The X-ray is padded to a square, resized, read by a ResNet-50, joined with the child's sex, and turned into a bone age in months.">
</picture>

The model is a ResNet-50 pretrained on ImageNet. Its image features are joined with the child's sex, then passed through two small layers that output one number.

1. **Prepare the images.** Each X-ray is padded to a square and then resized, so the hand keeps its proportions.
2. **Normalize the target.** The model learns bone age minus the training mean (127.31 months), divided by the standard deviation (41.19). Predictions are converted back to months.
3. **Train at 256 px, then at 512 px.** Each stage runs for 10 epochs, and the second starts from the first one's weights. Both together took 2.9 hours, and all six models took 8.8.
4. **Vary the training images.** Each one gets a small random rotation, shift, and brightness and contrast change.

Training used the AdamW optimizer, a peak learning rate of 0.0001, and mean absolute error as the loss. The [training log](training.md) lists every setting, run and training time.

Two choices made this fit on a 4 GB GTX 1650. At 512 px only four images fit at once, so weights were updated after every 16. Batch normalization also kept its ImageNet statistics, because such small batches give unreliable ones. Training ran in 32-bit precision, since 16-bit gave invalid numbers on this card.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning-curve-dark.svg">
  <img src="figures/learning-curve-light.svg" width="100%" alt="Training and validation error over 20 epochs. Validation error falls from 9.8 to 6.8 months at 256 px, then to 6.1 at 512 px.">
</picture>

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/model-errors-dark.svg">
  <img src="figures/model-errors-light.svg" width="100%" alt="Average error in months on RSNA's separate X-rays: always guessing the average 34.0, 256 px with sex hidden 9.25, 512 px with sex hidden 8.23, 256 px 7.18, 512 px final model 6.30.">
</picture>

| Average error in months | Outside test | Boys | Girls | Validation |
|---|---|---|---|---|
| Always guess the average | 33.99 | 36.15 | 31.43 | 33.52 |
| 256 px, sex hidden | 9.25 | 8.98 | 9.57 | 8.77 |
| 512 px, sex hidden | 8.23 | 7.70 | 8.84 | 7.94 |
| 256 px | 7.18 | 6.68 | 7.78 | 6.76 |
| 256 px, contrast evened out | 7.07 | 6.51 | 7.73 | 6.73 |
| 512 px, contrast evened out | 6.23 | 5.76 | 6.78 | 6.14 |
| **512 px (final model)** | **6.30** | **5.85** | **6.83** | **6.14** |

*Mean absolute error. The boys and girls columns are from the outside test. The final model was chosen on validation, before the outside test.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/predicted-vs-true-dark.svg">
  <img src="figures/predicted-vs-true-light.svg" width="100%" alt="Predicted against true bone age. 59% of guesses are within 6 months, 86% within 1 year and 99% within 2 years.">
</picture>

The table below shows how many months of error each change removed, comparing models on the same X-rays. The 95% intervals come from a paired bootstrap.

| Change | Outside test | Validation |
|---|---|---|
| Telling the 512 px model the child's sex | 1.93 (1.63 to 2.22) | 1.80 (1.52 to 2.09) |
| Going from 256 px to 512 px images | 0.88 (0.68 to 1.11) | 0.62 (0.43 to 0.82) |
| Evening out the contrast at 512 px | 0.07 (−0.03 to 0.18) | 0.00 (−0.11 to 0.10) |

- **Sex matters most.** Sex says little on its own, though: guessing the average for boys or for girls still gives an error of 32.7 months on the outside test.
- **Larger images probably help.** The 512 px model also had 10 more epochs of training, so the gain can't be put down to image size alone.
- **Evening out the contrast made no clear difference.** Both intervals include zero, so the simpler model was kept.
- **Averaging both 512 px models adds little.** In validation it removed 0.06 months (0.00 to 0.12).

## Where the model goes wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/errors-by-age-dark.svg">
  <img src="figures/errors-by-age-light.svg" width="100%" alt="Average signed error by age on RSNA's separate X-rays. Boys aged 2 to 4 are guessed 9 months too old. Girls aged 12 to 14 are guessed 6 months too young.">
</picture>

- **Two weak spots showed up in both sets of X-rays.** Boys aged 2 to 6 are guessed too old, by 5 to 9 months here and 4 to 7 in validation. Girls aged 12 to 14 are guessed too young, by 6 months here and 4 in validation.
- **One didn't repeat.** In validation, boys aged 6 to 10 were also guessed about 5 months too old. Here the difference is 1 month or less.
- **It does well at 14 to 16 years,** with average errors of 4.0 months for boys and 4.8 for girls.
- **A few X-rays are far off.** The largest error is 46 months.

Groups with fewer than 10 X-rays are left out of the chart. Girls aged 16 to 18 number only 14, so that bar is uncertain.

## Where the model looks

![Eight hand X-rays with orange heatmaps, mostly over the knuckles and wrist](heatmaps.png)

*Grad-CAM heatmaps of the final model. Top: four typical cases. Bottom: the four largest errors. X-rays from the RSNA Pediatric Bone Age Challenge dataset [1].*

Most of the influence falls on the knuckles and wrist, including the growth areas at the ends of the bones. Some also falls near the "L" marker that shows which hand it is, which says nothing about age.

## How this compares with published results

- **Challenge winner on the same X-rays as this project's outside test:** 6.8 months, measured in a 2024 study [2]. This project's model scores 6.30 there. The study didn't use this project's setup, so treat the two as similar rather than ranked.
- **Challenge winner on the challenge's own test:** 4.2 months on 200 images. Each true value there combined six separate readings [1].
- **Individual reviewers:** 4.8 to 7.0 months from the reviewers' average on those 200 images [1].

This project's model hasn't been scored on the 200 images, so it can't be compared with the last two. The gap between 6.8 and 4.2 for one model suggests how much a score depends on the test images and their labels.

## Limits

- **Imperfect labels.** Each true value comes from a clinical report, and readers differ. Part of the measured error is disagreement about the label.
- **One training run per model.** The intervals cover which X-rays were held out, not the luck of a single run.
- **Possible repeat patients.** The files carry no patient identifiers, so the same child could appear in more than one set.
- **One source.** The outside test comes from the same challenge as the training X-rays. The model hasn't been tested on X-rays from other hospitals.
- **Few heatmaps.** Eight images can suggest what the model uses, but can't prove it.

This is a research project, not a medical device.

## References

1. Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. [The RSNA Pediatric Bone Age Machine Learning Challenge](https://pmc.ncbi.nlm.nih.gov/articles/PMC6358027). *Radiology* 2018; 290(2):498-503.
2. Santomartino SM, Putman K, Beheshtian E, Parekh VS, Yi PH. [Evaluating the Robustness of a Deep Learning Bone Age Algorithm to Clinical Image Variation Using Computational Stress Testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC11140516). *Radiology: Artificial Intelligence* 2024; 6(3):e230240.
