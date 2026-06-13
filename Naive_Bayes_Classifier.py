import glob
import os
import math
import re
from collections import defaultdict

def load_data(directory):
    x = []
    y = []

    #using glob to find all files starting with HAM and SPAM
    for f in glob.glob(os.path.join(directory, "HAM.*.txt")):
        with open(f, 'r', encoding='utf-8', errors='ignore') as file:
            x.append(file.read())
            y.append(0)
    for f in glob.glob(os.path.join(directory, "SPAM.*.txt")):
        with open(f, 'r', encoding='utf-8', errors='ignore') as file:
            x.append(file.read())
            y.append(1)
    return x, y

#helper function to tokenize text. Uses a simple regex to extract words. You can also use nltk.word_tokenize here.
def tokenize(text):
    
    #lowercase and extract alphanumeric words
    return re.findall(r'\b\w+\b', text.lower())


def nb_train(x, y):

    model = {
        'ham_count': 0,
        'spam_count': 0,
        'ham_fd': defaultdict(int),
        'spam_fd': defaultdict(int)
    }
    
    for doc, label in zip(x, y):
        words = tokenize(doc)
        if label == 0:  # HAM
            model['ham_count'] += 1
            for word in words:
                model['ham_fd'][word] += 1
        else:           # SPAM
            model['spam_count'] += 1
            for word in words:
                model['spam_fd'][word] += 1
                
    return model

def nb_test(docs, trained_model, use_log=False, smoothing=False):
    #Tests the Naive Bayes classifier on unseen documents.
    predictions = []
    
    #precompute totals and vocabulary size
    total_ham_words = sum(trained_model['ham_fd'].values())
    total_spam_words = sum(trained_model['spam_fd'].values())
    
    #vocabulary V is the number of unique words across BOTH classes
    vocab = set(trained_model['ham_fd'].keys()).union(set(trained_model['spam_fd'].keys()))
    vocab_size = len(vocab)
    
    #prior probabilities P(C)
    total_docs = trained_model['ham_count'] + trained_model['spam_count']
    p_ham_prior = trained_model['ham_count'] / total_docs
    p_spam_prior = trained_model['spam_count'] / total_docs

    for doc in docs:
        words = tokenize(doc)
        
        if use_log:
            score_ham = math.log(p_ham_prior) if p_ham_prior > 0 else float('-inf')
            score_spam = math.log(p_spam_prior) if p_spam_prior > 0 else float('-inf')
        else:
            score_ham = p_ham_prior
            score_spam = p_spam_prior
            
        for word in words:
            ham_word_count = trained_model['ham_fd'].get(word, 0)
            spam_word_count = trained_model['spam_fd'].get(word, 0)
            
            #apply add-one smoothing if enabled
            if smoothing:
                p_word_ham = (ham_word_count + 1) / (total_ham_words + vocab_size)
                p_word_spam = (spam_word_count + 1) / (total_spam_words + vocab_size)
            else:
                p_word_ham = ham_word_count / total_ham_words if total_ham_words > 0 else 0.0
                p_word_spam = spam_word_count / total_spam_words if total_spam_words > 0 else 0.0
            
            #update scores based on log preference
            if use_log:
                score_ham += math.log(p_word_ham) if p_word_ham > 0 else float('-inf')
                score_spam += math.log(p_word_spam) if p_word_spam > 0 else float('-inf')
            else:
                score_ham *= p_word_ham
                score_spam *= p_word_spam
                
        #classify based on highest score
        if score_spam > score_ham:
            predictions.append(1)
        else:
            predictions.append(0)
            
    return predictions

#calculates the F1-score of the predictions
def f_score(y_true, y_pred):
    
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
        
    return 2 * (precision * recall) / (precision + recall)


if __name__ == "__main__":
    # 1. load the training data and train the model
    print("Loading training data...")
    x_train, y_train = load_data("./SPAM_training_set/")
    print("Training model...")
    model = nb_train(x_train, y_train)
    
    # 2. load the test data
    print("Loading test data...")
    x_test, y_test = load_data("./SPAM_test_set/")
    
    # 3. part (c) Experiments: Running all 4 configurations
    print("\n--- Running Experiments ---")
    configs = [
        {"use_log": False, "smoothing": False},
        {"use_log": False, "smoothing": True},
        {"use_log": True,  "smoothing": False},
        {"use_log": True,  "smoothing": True}
    ]
    
    for cfg in configs:
        print(f"Testing with use_log={cfg['use_log']}, smoothing={cfg['smoothing']}...")
        y_pred = nb_test(x_test, model, use_log=cfg['use_log'], smoothing=cfg['smoothing'])
        score = f_score(y_test, y_pred)
        print(f"F1-Score: {score:.4f}\n")
