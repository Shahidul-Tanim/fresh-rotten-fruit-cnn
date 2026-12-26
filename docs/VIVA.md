# Viva questions and answers
1. **Why a CNN?** It learns visual features itself and shares weights, so it needs far fewer parameters than a dense network.
2. **What does convolution do?** A small filter slides over the image and measures how strongly each region matches a pattern.
3. **Why ReLU?** It adds non-linearity cheaply and reduces vanishing gradients.
4. **Why max pooling?** Less computation and some tolerance to small shifts.
5. **Why global average pooling?** It gives one value per filter, with far fewer weights than flattening.
6. **Why sigmoid and binary cross-entropy?** One probability for two classes, and the matching loss.
7. **Why resize and normalise?** The network needs a fixed input shape; 0–1 values train more stably.
8. **Why convert BGR to RGB?** OpenCV loads BGR; colour order must be consistent.
9. **What is augmentation?** Random changes to training images that reduce overfitting.
10. **What is data leakage?** Test information reaching training, e.g. augmented copies in both sets.
11. **Validation vs test set?** Validation guides training decisions; test is for the final score.
12. **What is overfitting?** Training accuracy keeps rising while validation stalls or loss rises.
13. **What does dropout do?** Randomly disables units in training so the model does not rely on a few.
14. **Precision vs recall?** Precision: of those predicted rotten, how many were. Recall: of truly rotten, how many were found.
15. **F1-score?** Harmonic mean of precision and recall.
16. **Which error is worse?** Usually rotten called fresh, because bad fruit reaches the buyer.
17. **Is confidence the chance of being right?** Not necessarily; networks can be overconfident.
18. **What happens with a non-fruit image?** It is still forced into one of two classes.
