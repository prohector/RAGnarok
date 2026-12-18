import re  
import nltk
from nltk.corpus import stopwords
from collections import Counter  
from functools import lru_cache 
from nltk.stem import PorterStemmer 

try:
    ENGLISH_STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    ENGLISH_STOP_WORDS = set(stopwords.words("english"))

stemmer = PorterStemmer()  
word_re = re.compile(r"[a-z0-9]+")  
MAX_TERM_LEN = 40  # μέγιστος αριθμός όρων

@lru_cache(maxsize=None)  # αποθήκευση αποτελεσμάτων ώστε να τρέχει πιο γρήγορα

def stem(word):  
    return stemmer.stem(word)  # επιστροφή της ρίζας μιας λέξης

def clean_text(text):  
    text = text.lower()  # μετατροπή σε πεζά γράμματα
    return " ".join(word_re.findall(text))  # μόνο γράμματα ή ψηφία, χωρισμένα με κενό

def preprocess(text):  
    words = word_re.findall(text.lower())  # μετατροπή σε πεζά και διαχωρισμός λέξεων
    tokens = []  
    for w in words:  
        if len(w) < 2 or len(w) > MAX_TERM_LEN:  # αν η λέξη είναι πολύ μικρή ή πολύ μεγάλη
            continue  
        if w in ENGLISH_STOP_WORDS:  # αν η λέξη είναι stopword
            continue        
        tokens.append(stem(w))  # αλλιώς προσθήκη στη λίστα tokens της ρίζας της λέξης
    return tokens  

def count_terms(tokens):  
    return Counter(tokens)  # επιστροφή σε λεξικό της συχνότητας εμφάνισης κάθε όρου

def doc_text(doc): 
    return doc["title"] + " " + doc["abstract"] + " " + doc["mesh"]  

def raw_text(doc):  
    return (doc["title"] + ". " + doc["abstract"]).strip()  



