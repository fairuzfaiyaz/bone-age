# Model card

## The model

- **Task:** estimate bone age in months from an X-ray of a child's hand and the child's sex.
- **Design:** ResNet-50 pretrained on ImageNet, joined with the sex input, then two layers that output one number.
- **Input:** one X-ray, padded to a square and resized to 512 × 512 pixels.
- **Run name:** `r512`. The weights aren't in this repository because they're too big for it. [SETUP.md](../SETUP.md) shows how to train them.

## What it's for

Learning, research and demonstration.

**It isn't for medical use.** It hasn't been reviewed by any regulator or tested in a clinic. Don't use it to make decisions about a child.

## Data

12,611 labeled X-rays from the [RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017), taken at two US children's hospitals: 6,833 of boys and 5,778 of girls, with bone ages from 1 to 228 months. 11,186 were used for training and 1,425 for validation. The labels come from clinical radiology reports.

## How well it works

| Group | Outside test X-rays | Average error, months | Validation X-rays | Average error, months |
|---|---|---|---|---|
| All | 1,425 | 6.30 | 1,425 | 6.14 |
| Boys | 773 | 5.85 | 771 | 6.06 |
| Girls | 652 | 6.83 | 654 | 6.23 |

The outside test is RSNA's separate validation set, which wasn't used in training or for choosing the model. There, 59% of guesses are within 6 months, 86% within 1 year and 99% within 2 years.

## Known weaknesses

- It guesses 4 to 9 months too old, on average, for boys aged 2 to 6.
- It guesses 4 to 6 months too young, on average, for girls aged 12 to 14.
- It has seen very few children under 2 or over 18.
- Single guesses can be far off. The largest error is 46 months.
- It pays some attention to the "L" marker on the X-ray, which says nothing about age.
- The outside test comes from the same challenge as the training X-rays. It hasn't been tested on X-rays from other hospitals or countries, or on children with bone diseases as a separate group.
