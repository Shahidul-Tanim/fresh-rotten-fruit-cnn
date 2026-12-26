# Project explanation
Sorting spoiled fruit by hand is slow and inconsistent. This project tests whether a small
CNN can separate fresh from rotten fruit in ordinary photos.

Pipeline: select a balanced subset of original images → clean and resize → split into
train/validation/test → augment the training data → train the CNN → evaluate once on the
test set → serve the saved model in a Streamlit app.

A CNN learns small filters. Early layers respond to edges and colours; deeper layers combine
them into patterns such as dark patches or mould texture. Pooling shrinks the feature maps,
and the final sigmoid turns the features into a probability of "rotten".

Results and interpretation: see README.md after training. Add two or three sentences of your
own about which fruits and which mistakes stand out.
