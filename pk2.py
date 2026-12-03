import nltk
from nltk.corpus import gutenberg
from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures
nltk.download('gutenberg')
nltk.download('punkt')
nltk.download('punkt_tab')
text = gutenberg.raw('bryant-stories.txt')
words = [w.lower() for w in nltk.word_tokenize(text) if w.isalpha()]
finder = BigramCollocationFinder.from_words(words)
finder.apply_freq_filter(3)
bigram_measures = BigramAssocMeasures()
print("10 лучших биграмм по PMI:")
for i, bigram in enumerate(finder.nbest(bigram_measures.pmi, 10), 1):
    print(f"{i}. {bigram}")
