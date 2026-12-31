# Project explanation
Sorting spoiled fruit by hand is slow and inconsistent. This project tests whether a small
CNN can separate fresh from rotten fruit in ordinary photos.

Pipeline: select a balanced subset of original images → clean and resize → split into
train/validation/test → augment the training data → train the CNN → evaluate once on the
test set → serve the saved model in a Streamlit app.

A CNN learns small filters. Early layers respond to edges and colours; deeper layers combine
them into patterns such as dark patches or mould texture. Pooling shrinks the feature maps,
and the final sigmoid turns the features into a probability of "rotten".

Results: the model reached 91.33% accuracy on 150 unseen test images. It was best on apple, banana and guava, and weakest on grape and orange, though each fruit had only 18 to 20 test images. It missed more rotten fruit (9 called fresh) than it falsely flagged fresh fruit (4 called rotten). In informal tests on outside photos, it also called two partly decayed fruits fresh with high confidence, so its confidence score should not be treated as proof of correctness.
