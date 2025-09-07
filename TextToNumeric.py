from TokenizeBeta import tokenize
#from LemmatizeBeta import Lemmatize
import random
import numpy as np
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
words, classes, documents = tokenize()
#Lemmatize(words, classes)
#print(documents)

def convertwordstonumeric():
    # create our training data
    training = []
    # create an empty array for our output
    output_empty = [0] * len(classes)
    #print("output_empty: ",output_empty)
    # training set, bag of words for each sentence
    for index,doc in enumerate(documents):
        # initialize our bag of words
        bag = []
        # list of tokenized words for the pattern
        pattern_words = doc[0]
        #print("pattern_words: ",pattern_words)
        
        # lemmatize each word - create base word, in attempt to represent related words
        if index == 0:
            pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
            print("pattern_words lemmatized: ",pattern_words)
            print(f"words: ",words)
        
        #print("words: ",words)
        # create our bag of words array with 1, if word match found in current pattern
        for w in words:
            bag.append(1) if w.lower() in pattern_words else bag.append(0)
        print(f"bag: ",bag)
        continue
        #print("bag: ",bag)
        # output is a '0' for each tag and '1' for current tag (for each pattern)
        output_row = list(output_empty)
        
        #print("classes.index(doc[1]): ",classes.index(doc[1]))
        output_row[classes.index(doc[1])] = 1
        #print("output_row: ",output_row)
        #print("classes.index(doc[1]): ",classes.index(doc[1]))
        training.append([bag, output_row])
        #print("training: ",training[0])
    #print("training: ",training)
    #print("training: ",training)

    # shuffle our features and turn into np.array
    """random.shuffle(training)

    train_x = np.array([item[0] for item in training])
    train_y = np.array([item[1] for item in training])

    return train_x, train_y"""

convertwordstonumeric()