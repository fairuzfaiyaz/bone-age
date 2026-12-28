# Predicting bone age from hand X-rays

## Summary

A neural network trained on one 4 GB home graphics card predicts bone age from a child's hand X-ray with an average error of **6.14 months**. Always guessing the average bone age gives an error of 33.5 months. Both are measured on 1,425 X-rays that were held out of training.

The clearest finding is how much the child's sex matters. Hiding that one yes/no input from the same network raises the error to 7.94 months, a difference of 1.80 months (95% interval 1.52 to 2.09).

## Why bone age matters

Bone age describes how mature a child's skeleton is, judged from an X-ray of the left hand. Doctors compare it with the child's real age to help spot growth disorders. Girls' bones mature earlier than boys', so the same X-ray can mean a different bone age depending on sex.

This project asks two questions: how accurate a model can be when trained on ordinary home hardware, and which choices make the difference.

## Data

The X-rays come from the [RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017), downloaded from the [Kaggle copy](https://www.kaggle.com/datasets/kmader/rsna-bone-age). Its 12,611 labeled images were taken at two US children's hospitals. The labels are the bone ages in the original clinical radiology reports [1].

- **Checks:** every image was readable, no label was missing and no two files were identical.
- **Boys and girls:** 6,833 X-rays of boys (mean bone age 135 months) and 5,778 of girls (118 months).
- **Split:** 11,186 images for training and 1,425 held out for validation, with the same mix of sex and bone age in both. The Kaggle copy has no labels for the challenge's own test images, so they weren't used.

The [step 1 notebook](../01-data-and-baseline.ipynb) shows all of this with charts.

## Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pipeline-dark.svg">
  <img src="figures/pipeline-light.svg" width="100%" alt="The X-ray is padded to a square, resized, read by a ResNet-50, joined with the child's sex, and turned into a bone age in months.">
</picture>

The model is a ResNet-50 pretrained on ImageNet. Its image features are joined with the child's sex, then passed through two small layers that output one number.

1. **Prepare the images.** Each X-ray is padded to a square and then resized, so the hand keeps its proportions.
2. **Normalize the target.** The model learns bone age minus the training mean (127.31 months), divided by the standard deviation (41.19). Predictions are converted back to months.
3. **Train at 256 px, then at 512 px.** Each stage runs for 10 epochs, and the second starts from the first one's weights. Both together took about 3 hours.
4. **Vary the training images.** Each one gets a small random rotation, shift, and brightness and contrast change.

Training used the AdamW optimizer, a peak learning rate of 0.0001, and mean absolute error as the loss. The [training log](training.md) lists every setting, run and training time.

Two choices made this fit on a 4 GB GTX 1650. At 512 px only four images fit at once, so weights were updated after every 16. Batch normalization also kept its ImageNet statistics, because such small batches give unreliable ones. Training ran in 32-bit precision, since 16-bit gave invalid numbers on this card.

## Results

The 512 px model with the sex input is the best single model, at 6.14 months.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/model-errors-dark.svg">
  <img src="figures/model-errors-light.svg" width="100%" alt="Average error in months: always guessing the average 33.5, 256 px with sex hidden 8.77, 512 px with sex hidden 7.94, 256 px 6.76, 512 px final model 6.14.">
</picture>

| Model | All | Boys | Girls |
|---|---|---|---|
| Always the average bone age | 33.52 | 35.86 | 30.76 |
| 256 px, without sex | 8.77 | 8.65 | 8.92 |
| 512 px, without sex | 7.94 | 7.61 | 8.32 |
| 256 px, with sex | 6.76 | 6.48 | 7.09 |
| 256 px, with sex, contrast evened out | 6.73 | 6.43 | 7.08 |
| 512 px, with sex, contrast evened out | 6.14 | 6.08 | 6.22 |
| **512 px, with sex (final model)** | **6.14** | **6.06** | **6.23** |

*Mean absolute error in months on the 1,425 validation X-rays. Lower is better.*

The differences below compare models on the same X-rays. The intervals come from a paired bootstrap.

| Change | Error reduction, months | 95% interval |
|---|---|---|
| Adding the sex input at 512 px | 1.80 | 1.52 to 2.09 |
| Going from 256 px to 512 px | 0.62 | 0.43 to 0.82 |
| Averaging both 512 px models with sex | 0.06 | 0.00 to 0.12 |
| Evening out the contrast at 512 px | 0.00 | −0.11 to 0.10 |

- **Sex matters most.** The 256 px models agree, at 6.76 with it and 8.77 without. Sex says little on its own, though: guessing the average for boys or for girls still gives an error of 32.2 months.
- **Larger images probably help.** The 512 px model also had 10 more epochs of training, so the gain can't be put down to image size alone.
- **Evening out the contrast didn't help.** Some X-rays are very faint, but fixing that left the average error unchanged.

## Where the model goes wrong

The errors are not spread evenly across ages.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/errors-by-age-dark.svg">
  <img src="figures/errors-by-age-light.svg" width="100%" alt="Average signed error by age. Boys aged 2 to 10 are guessed 4 to 7 months too old. Girls aged 12 to 14 are guessed 4 months too young.">
</picture>

In absolute terms, the model is most accurate at 14 to 16 years, with average errors of 3.7 months for boys and 3.8 for girls. It is least accurate for boys of 8 to 10, at 9.6 months. A few single cases are far off, the worst by 45 months.

## Where the model looks

![Eight hand X-rays with orange heatmaps, mostly over the knuckles and wrist](heatmaps.png)

*Grad-CAM heatmaps of the final model. Top: four typical cases. Bottom: the four largest errors. X-rays from the RSNA Pediatric Bone Age Challenge dataset [1].*

Most of the influence falls on the knuckles and wrist, including the growth areas at the ends of the bones. Some also falls near the "L" marker that shows which hand it is, which says nothing about age.

## How this compares with published results

These scores can't be ranked directly against published ones, because each was measured on different X-rays.

- **Challenge winner:** 4.2 months on the challenge's 200 test images. Each true value there combined six separate readings [1].
- **The same winning model, tested later:** 6.8 months on RSNA's separate 1,425-image validation set [2].
- **Individual reviewers:** 4.8 to 7.0 months from the reviewers' average on the 200 test images [1].

The gap between the first two suggests how much a score depends on the test images and their labels.

## Limits

- **No independent test yet.** The best epoch was chosen on the same X-rays used for scoring, so 6.14 may be slightly optimistic.
- **Imperfect labels.** Each true value comes from a clinical report, and readers differ. Part of the measured error is disagreement about the label.
- **One training run per model.** The intervals cover which X-rays were held out, not the luck of a single run.
- **Possible repeat patients.** The files carry no patient identifiers, so the same child could appear in both training and validation.
- **Two hospitals.** The model hasn't been tested on X-rays from anywhere else.
- **Few heatmaps.** Eight images can suggest what the model uses, but can't prove it.

This is a research project, not a medical device.

## References

1. Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. [The RSNA Pediatric Bone Age Machine Learning Challenge](https://pmc.ncbi.nlm.nih.gov/articles/PMC6358027). *Radiology* 2018; 290(2):498-503.
2. Santomartino SM, Putman K, Beheshtian E, Parekh VS, Yi PH. [Evaluating the Robustness of a Deep Learning Bone Age Algorithm to Clinical Image Variation Using Computational Stress Testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC11140516). *Radiology: Artificial Intelligence* 2024; 6(3):e230240.
