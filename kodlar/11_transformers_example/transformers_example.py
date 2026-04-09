"""
siniflandirma projesi
positive ve negative commentlerden olusan bir veri seti

"""

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import string
from collections import Counter

# %% verinin tanimlanmasi ve veri on isleme

positive_sentences = [
"this is amazing",
"i really like this",
"this product is fantastic",
"absolutely wonderful experience",
"i enjoyed this a lot",
"highly recommended",
"this made me very happy",
"great quality and design",
"i love how this works",
"this exceeded my expectations",
"very satisfying result",
"excellent performance",
"superb quality",
"i am very pleased",
"this is brilliant",
"totally worth it",
"i would buy this again",
"very impressive",
"outstanding experience",
"top notch service",
"this works perfectly",
"i am delighted",
"extremely useful",
"this is perfect",
"i appreciate this",
"great value for money",
"very comfortable",
"this is outstanding",
"i am impressed",
"this is awesome",
"great job",
"simply the best",
"i love it",
"very nice product",
"this is beautiful",
"fantastic work",
"really good quality",
"i am satisfied",
"this is great",
"perfect choice",
"high quality",
"super easy to use",
"very helpful",
"i like it a lot",
"this is incredible",
"works like a charm",
"very efficient",
"pleasant experience",
"superb service",
"very reliable",
"amazing results",
"this is lovely",
"i enjoyed using this",
"highly effective",
"very clean design",
"top quality",
"this is excellent",
"great experience",
"i am happy with this",
"really enjoyable",
"this is so good",
"great performance",
"very smooth",
"i recommend this",
"this is fantastic",
"so impressive",
"i really enjoyed it",
"this is brilliant",
"very well done",
"nice and simple",
"this is perfect",
"i like the design",
"great support",
"very nice",
"awesome quality",
"this is useful",
"very good",
"i love the features",
"perfectly designed",
"excellent quality",
"this is remarkable",
"very convenient",
"so good",
"i am very happy",
"this is great",
"really nice",
"wonderful quality",
"very positive experience",
"great usability",
"this is impressive",
"very smooth operation",
"top performance",
"highly enjoyable",
"this is fantastic",
"really great",
"very pleasing",
"i like this",
"this is amazing",
"super quality",
"this is wonderful",
"i absolutely love this",
"very enjoyable experience",
"this works great",
"i am very satisfied",
"fantastic quality",
"this is very useful",
"i like this product",
"great performance overall",
"this is impressive",
"very good experience",
"i feel happy using this",
"excellent design",
"this is really nice",
"i appreciate the quality",
"very smooth experience",
"this is outstanding",
"great and reliable",
"i am pleased with this",
"this is amazing quality",
"very comfortable to use",
"i enjoyed every moment",
"this is well made",
"i highly recommend it",
"very effective",
"this is fantastic work",
"great value",
"i love the simplicity",
"this is very good",
"excellent results",
"i like how it works",
"this is perfect for me",
"very good quality",
"this is beautiful design",
"i feel satisfied",
"great features",
"this is excellent",
"very impressive work",
"i love using this",
"this is a great product",
"very helpful and useful",
"this is top quality",
"i am happy with the result",
"great functionality",
"this is very nice",
"excellent performance",
"i am glad i got this",
"this is so useful",
"very good choice",
"this is reliable",
"great design",
"i really like it",
"this is awesome quality",
"very efficient system",
"this is fantastic experience",
"great results",
"i am very happy with it",
"this is perfect quality",
"very easy to use",
"this is well designed",
"i enjoy using this",
"great overall experience",
"this is outstanding quality",
"very nice and clean",
"this is super useful",
"i like everything about it",
"great work",
"this is highly useful",
"very enjoyable",
"this is brilliant work",
"great usability",
"i am very impressed",
"this is high quality",
"very positive result",
"this is amazing work",
"i really appreciate this",
"great execution",
"this is very effective",
"i am satisfied with this",
"very strong performance",
"this is excellent quality",
"great experience overall",
"i love this product",
"this is super nice",
"very helpful product",
"this is great quality",
"i am really happy",
"very smooth functionality",
"this is reliable and good",
"great and useful",
"this is awesome",
"i like it very much",
"very pleasant to use",
"this is perfect",
"great outcome",
"this is very impressive",
"i enjoyed this experience"
]

negative_sentences = [
"i do not like this",
"this is terrible",
"very disappointing",
"i hate this",
"this is awful",
"not worth the money",
"bad experience",
"poor quality",
"this is frustrating",
"i am unhappy",
"very bad",
"this is useless",
"not recommended",
"waste of time",
"very annoying",
"this is horrible",
"i regret buying this",
"terrible service",
"low quality",
"this is disappointing",
"not good",
"i am not satisfied",
"very poor performance",
"this is unacceptable",
"bad design",
"i dislike this",
"very slow",
"this is broken",
"not working properly",
"very bad experience",
"this is disappointing",
"poor results",
"i am disappointed",
"this is not good",
"very frustrating",
"low performance",
"this is terrible",
"not useful",
"very weak",
"i hate it",
"bad quality",
"this is annoying",
"not worth it",
"very poor",
"this is awful",
"bad support",
"not impressive",
"very unreliable",
"this is a mess",
"i do not recommend this",
"poor usability",
"very bad design",
"this is disappointing",
"not effective",
"very confusing",
"this is terrible",
"bad experience overall",
"not good at all",
"very disappointing",
"this is frustrating",
"low quality product",
"i am unhappy with this",
"very poor service",
"this is bad",
"not satisfactory",
"very annoying experience",
"this is useless",
"bad performance",
"not reliable",
"very poor results",
"this is horrible",
"not convenient",
"very bad quality",
"this is disappointing",
"not efficient",
"very slow performance",
"this is frustrating",
"bad functionality",
"not enjoyable",
"very poor quality",
"this is terrible",
"not user friendly",
"very disappointing",
"this is bad",
"not good quality",
"very weak performance",
"this is annoying",
"bad overall",
"not recommended at all",
"very bad experience",
"this is awful",
"not satisfying",
"very poor design",
"this is frustrating",
"bad choice",
"not good enough",
"very disappointing",
"this is very bad",
"i do not enjoy this",
"very poor experience",
"this is not useful",
"i am not happy",
"terrible quality",
"this is disappointing",
"i dislike using this",
"bad performance overall",
"this is not impressive",
"very bad experience",
"i feel frustrated",
"poor design",
"this is really bad",
"i do not appreciate this",
"very rough experience",
"this is unacceptable",
"not reliable at all",
"i am disappointed",
"this is low quality",
"very uncomfortable to use",
"i regret using this",
"this is poorly made",
"i would not recommend it",
"very ineffective",
"this is terrible work",
"bad value",
"i hate the simplicity",
"this is very poor",
"unsatisfactory results",
"i do not like how it works",
"this is not for me",
"very low quality",
"this is ugly design",
"i feel dissatisfied",
"bad features",
"this is awful",
"very weak work",
"i hate using this",
"this is a bad product",
"not helpful at all",
"this is low standard",
"i am unhappy with the result",
"bad functionality",
"this is very bad",
"poor performance",
"i regret buying it",
"this is not useful at all",
"very bad choice",
"this is unreliable",
"bad design overall",
"i really dislike it",
"this is terrible quality",
"very inefficient system",
"this is frustrating experience",
"poor results",
"i am very unhappy with it",
"this is poor quality",
"very difficult to use",
"this is badly designed",
"i do not enjoy this",
"bad overall experience",
"this is low standard quality",
"very messy and confusing",
"this is not useful",
"i dislike everything about it",
"poor work",
"this is barely useful",
"very unpleasant",
"this is terrible work",
"bad usability",
"i am not impressed",
"this is cheap quality",
"very negative result",
"this is disappointing work",
"i do not appreciate this",
"bad execution",
"this is ineffective",
"i am not satisfied with this",
"very weak performance",
"this is poor quality",
"bad experience overall",
"i hate this product",
"this is not nice",
"very unhelpful product",
"this is bad quality",
"i am really disappointed",
"very slow functionality",
"this is unreliable and bad",
"poor and useless",
"this is terrible",
"i do not like it at all",
"very annoying to use",
"this is not good",
"bad outcome",
"this is not impressive",
"i regret this experience"
]

# veri on isleme
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

# veri seti olusturma
data = positive_sentences + negative_sentences
labels = [1] * len(positive_sentences) + [0] * len(negative_sentences)

# veriyi on isle
data = [preprocess(sentence) for sentence in data]

# vocab (keliem dagarcigi) olustur
all_words = " ".join(data).split()
word_counts = Counter(all_words)
vocab = {word: idx+1 for idx, (word, _) in enumerate(word_counts.items())}
vocab["<PAD>"] = 0 # padding icin ozel token tanimla

# veriyi tensorlere cevirme
max_len = 15
def sentence_to_tensor(sentence, vocab, max_len = 15):
    tokens = sentence.split() # cumleyi tokenlara yani kelimelere ayir
    indices = [vocab.get(word,0) for word in tokens] # indeksleri alma
    indices = indices[:max_len]
    indices += [0] * (max_len - len(indices))
    return torch.tensor(indices)

X = torch.stack([sentence_to_tensor(sentence, vocab, max_len) for sentence in data])
y = torch.tensor(labels)

# train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state= 42)

# %% transformer modelinin olusturulması 
class TransformerClass(nn.Module):

    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, hidden_dim, num_classes):

        super(TransformerClass, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, max_len, embedding_dim))
        self.transformer = nn.Transformer(d_model = embedding_dim, # embedding vektor boyut
                                          nhead = num_heads, # multi head attention mekanizmasindaki baslik
                                          num_encoder_layers = num_layers, # transformer encode katmani sayisi
                                          dim_feedforward = hidden_dim) # encoder icinde bulunan gizli katman
        
        self.fc = nn.Linear(embedding_dim*max_len, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embedded = self.embedding(x) + self.positional_encoding
        output = self.transformer(embedded, embedded)
        output = output.view(output.size(0), -1)
        output = torch.relu(self.fc(output))
        output = self.out(output)
        output = self.sigmoid(output)
        return output

# %% training

vocab_size = len(vocab)
embedding_dim = 32
num_heads = 4
num_layers = 4
hidden_dim = 64
num_classes = 1 # olumlu yorumlar ve olumsuz yorumlar

model = TransformerClass(vocab_size, embedding_dim, num_heads, num_layers, hidden_dim, num_classes)

# loss ve optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.0005)

# training
number_epochs = 30
model.train() # modeli training moduna al
for epoch in range(number_epochs):
    optimizer.zero_grad() # gradyanlari sifirla
    output = model(X_train.long()).squeeze()
    loss = criterion(output, y_train.float())
    loss.backward() # gradyanlari hesapla
    optimizer.step()

    print(f"Epoch {epoch + 1}/{number_epochs} Loss: {loss}")

# %% test
model.eval()
with torch.no_grad():
    y_pred = model(X_test.long()).squeeze()
    y_pred = (y_pred > 0.5).float()

    y_pred_training = model(X_train.long()).squeeze()
    y_pred_training = (y_pred_training > 0.5).float()

accuracy = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {accuracy}")

accuracy_train = accuracy_score(y_train, y_pred_training)
print(f"Train accuracy: {accuracy_train}")