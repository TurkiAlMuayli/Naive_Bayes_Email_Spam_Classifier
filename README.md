## Naive Bayes Spam Classifier

A from-scratch implementation of a Multinomial Naive Bayes classifier for email
spam detection. Trained and evaluated on a labeled dataset of HAM and SPAM
text files, with support for log-space scoring and Laplace (add-one) smoothing.

### Features
- Bag-of-words document representation with regex tokenization
- Trains class-conditional word frequency distributions for HAM and SPAM
- Supports 4 configurations: raw probability vs. log-space, with/without smoothing
- Computes Precision, Recall, and F1-score for evaluation
- Handles unseen words gracefully (zero probability / smoothed fallback)

### Why log-space?
Multiplying many small probabilities causes floating-point underflow for long
documents. The log-space mode converts the product of probabilities into a sum
of log-probabilities, which is numerically stable and mathematically equivalent.

### Why Laplace smoothing?
Without smoothing, any word in the test set that was never seen during training
gets a probability of 0, which zeroes out the entire document score. Add-one
smoothing assigns a small non-zero probability to unseen words using:

    P(word | class) = (count + 1) / (total_words + vocab_size)

### Dataset format
The classifier expects two directories:

    SPAM_training_set/
      HAM.001.txt
      HAM.002.txt
      SPAM.001.txt
      ...
    SPAM_test_set/
      HAM.001.txt
      SPAM.001.txt
      ...

Each file contains the raw text of one email. Files are labeled by prefix
(HAM or SPAM) — no separate label file needed.

### Usage
    python Naive_Bayes_Classifier.py

The script trains on SPAM_training_set/, tests on SPAM_test_set/, and prints
the F1-score for all 4 configurations.

### Configurations tested
| use_log | smoothing | Notes                              |
|---------|-----------|------------------------------------|
| False   | False     | Raw probability, may underflow     |
| False   | True      | Raw probability + Laplace          |
| True    | False     | Log-space, unstable on unseen words|
| True    | True      | Log-space + Laplace (recommended)  |

### Requirements
No external dependencies — standard library only (glob, os, math, re, collections).
