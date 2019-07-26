Identifying Duplicate Question Pairs with Deep Learning
on Quora Dataset,
Project Proposal (MSCI 641)
Group- Ahmad Nayyar(20742695), Ganesh Rajasekar (20793591)
University of Waterloo, Canada
1. Problem Statement

The problem that we would be focusing on this project is the Kaggle Competition of Quora
Question pairs. The task is to identify similar pair of questions as multiple questions with same
context and intent can cause major confusion in the Quora discussion forum.In doing so, the seekers
would not have to go through the hassle of searching the best answer among many and writers
would not have to write variant versions of the similar content.Quora currently uses Random Forest
to identify similar question but with the success of deep networks it is highly probable that they
can surpass the previous benchmarks.
2. Data

The data set contains 404351 question pair along with the label identifying each example as either
positive - duplicates or negative – non duplicates.There are 255045 negative (non-duplicate) and
149306 positive (duplicate) instances. This is a clear case of class imbalance. We in our analysis
would overcome this class imbalance by using both over sampling and under sampling in different
ways. The data set contains qid1,qid2 as the question descriptors, id as the question pair descriptor,
questions themselves and the label for each pair. Even though, the labels are subjective but we
will consider them as correct.As part of the Kaggle challenge rules, Kaggle has supplemented the
test set with computer-generated question pairs.
Dataset-https://www.kaggle.com/c/quora-question-pairs/data
3. Related Work

Detecting similarity between sentences has been a major area of work in natural language processing
and for this particular problem we did a detailed literature review and found that major work
in deep learning models were based on the Siamese neural network architecture, where it’s a
symmetric neural network which encodes both the input sentences and converts them into vector
representation and the encoded vectors can then be compared using a distance metric as we see
in [2] to decide on the similarity. We understood that from [1] by combining Siamese network
output with other engineered features we could perform a classification using machine learning
models like Random Forest resulting in better results. We would be using these papers and their
recommendations and use them as reference in coming up with a design to solve the problem.
4. Methodology

There are variety of different architectures when it comes to identifying similar content. However, in
our case we would use a Siamese network which inherently used to find similarity between different
images. A Siamese network is nothing but a symmetrical network which computes the features of
the two given input and then finds the difference between the two feature sets with respect to a
particular metric. In our problem, instead of images as inputs we will be using question features
as the two inputs to the model. In addition, we would use this model in two different approaches:
1

(i)one pipelined with CNNs (i) the other one pipelined with classical machine learning algorithms.
The question features would be found by GLOVE embeddings in combination with Tf-idf counts.

    Method 1 RNN + Classical Machine Learning Model: In this approach we would
    input the question features into a symmetric bi-directional RNN architectures(Siamese net-
    work) and compare the two input feature sets that would in turn render a soft max value.
    Additional features would also be computed from the question bank like different similarity
    measures(Euclidian, cosine), number of words in a sentence, POS tags of a sentence , Tf-idf
    count of the sentence, different embeddings of the sentence. The soft max feature would
    be combined with the above computed features to form a large feature set corresponding to
    each question. These combined feature sets would then be the input to a classical machine
    learning algorithm to get the results. We have seen some works in the literature using XG-
    Boost and Logistic regression being used for such classification tasks. We intend and suggest
    to perform feature engineering, dimensionality reduction and use SVM, Random Forest and
    bring TF-IDF scores also into the picture.
    Method 2: Deep learning based model: As we have seen in the literature that there
    has been a wide variety of Deep learning architecture tried and we will be taking the Siamese
    Network with Distance Metric as the base line model. In the Siamese Network since we have
    two symmetrical networks, we will be designing a multiple Siamese network design with pre-
    trained word embedding layer using the Spacy/Glove Model(Embedding in which Work done
    in literaure shows good results).Similar to Paper1,how they used a GRU Siamese Network
    with 2-layered Similarity network to predict the similarity between two sentences we would
    be in the first attempt add another 1D-CNN Siamese Network as well, to pull out features.
    Hence by merging features from a GRU Siamese Network and a CNN Siamese Network then
    we will try to attempt the classification task using a fully connected layer. Hopefully this
    design will give us better results than the baseline model where we just use the distance
    metric score between the outputs of siamese network to make a prediction.As CNN yields
    great results in images due to the high spatial correlation of the pixels hence we can infer
    that CNN architecture works pretty well for inputs that are correlated in some manner. As
    similar content questions are semantically equivalent therefore CNN should converge to more
    than plausible results
    Method 3: Clustering: We have seen little work being done in terms of clustering
    similar pair of sentences, so we will be attempting different clustering techniques like K-
    Means,DBScan and BIRCH Clustering using different distance metric and compare the re-
    sults to see if a higher accuracy can be achieved. Though the labels are present in this dataset
    we would attempt an unsupervised clustering and compare the purity of clusters with the
    labels.

5. Evaluvation Plan

We would be splitting the data into training and validation data.The test data will be generated
after kaggle competition submission.We will be using the validation data to perform hyperparam-
eter tuning of our model. We will be using the GPU services in Google Collaboratory. We will be
performing a 5-time 5 fold validation and as the evaluvation metrics on each of the approach we
would be comparing the following in the classification task:

    Log Loss
    Accuracy
    F1 Score

References

[1] Ameya Godbole, Aman Dalmia, and Sunil Kumar Sahu. Siamese neural networks with random
forest for detecting duplicate question pairs.arXiv preprint arXiv:1801.07288, 2018.

[2] Yushi Homma, Stuart Sy, and Christopher Yeh. Detecting duplicate questions with deep
learning.