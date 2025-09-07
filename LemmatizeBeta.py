import nltk
nltk.download('averaged_perceptron_tagger_eng')
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet
import pickle
from TokenizeBeta import tokenize

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # Par défaut


def wordnet_pos(words):
    words = pos_tag(words)
    return words

def Lemmatize(words, classes):    

    ignore_words = ['?', '!', '.', ',', ':', ';', '(', ')', '[', ']', '{', '}', '!', '@', '#', '$', '%', '^', '&', '*', '-', '_', '=', '+', '<', '>', '?', "'s",'a', 'i', ]

    #find each word a original
    words_with_pos=wordnet_pos(words)

    #print(len(words), "words before lemmatization")

    # lemmatize, lower each word and remove duplicates
    words = [
                                            #Part-of-Speech (POS) rendre chaque mot en (nom, verbe, adjectif...) word a l'origine
            lemmatizer.lemmatize(w.lower(), pos=get_wordnet_pos(tag))
            for w, tag in words_with_pos
            if w not in ignore_words
        ]

    print("classes: ",classes)
    print("words: ",words)
    # words = all words, vocabulary
    #print (len(words), "words after lemmatization")

    #print Lemmatized words
    #print(words)

    pickle.dump(words,open('words.pkl','wb'))
    pickle.dump(classes,open('classes.pkl','wb'))

if __name__ == "__main__":

    """words, classes, documents = tokenize()

    words=Lemmatize(words, classes)
    wordsrun=[word for word in words if word.startswith('ru')]

    print(wordsrun)"""