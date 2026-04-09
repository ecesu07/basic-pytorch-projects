"""
Problem tanimi: mnist veri seti ile rakam siniflandirma projesi
MNIST
ANN: Yapay Sinir Aglari
"""

# %% library
import torch
import torch.nn as nn ## yapay sinir agi katmanlarini tanimlamak icin
import torch.optim as optim ## optm algoritmalarini iceren modul
import torchvision ## goruntu isleme ve pre defined modelleri icerir
import torchvision.transforms as transforms ## goruntu donusumleri yapmak
import matplotlib.pyplot as plt

# optional: cihazı belirle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# data loading
def get_data_loaders(batch_size = 64): # her iterasyonda islenecek veri miktari, batch size

    transform = transforms.Compose([
        transforms.ToTensor(), # goruntuyu tensora cevirir ve 0-255 -> 0-1 olceklendirir
        transforms.Normalize((0.5,), (0.5,)) # piksel degerlerini -1 ile 1 arasina olcekler
    ])

    # mnist veri setini indir ve egitim test kumelerini olustur
    train_set = torchvision.datasets.MNIST(root = "./data", train=True, download=True, transform= transform)
    test_set = torchvision.datasets.MNIST(root = "./data", train=False, download=True, transform= transform)

    # pytorch veri yukleyicisini olustur
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

# data visualization
def visualize_samples(loader, n):
    images, labels = next(iter(loader)) # ilk batchten goruntu ve etiketleri alalim
    fig, ax = plt.subplots(1, n, figsize=(10,5)) # n farkli goruntu icin gorsellestirme alani
    for i in range(n):
        ax[i].imshow(images[i].squeeze(), cmap = "gray") # gorseli gri tonlama olarak goster
        ax[i].set_title(f"Label: {labels[i].item()}") # goruntuye ait sinif etiketini baslik olarak yaz
        ax[i].axis("off") # eksenleri gizle
    plt.show()    

# %% define ann model

# yapay sinir agi class
class NeuralNetwork(nn.Module): # pytorchun nn.module sinifindan miras aliyor

    def __init__(self): ## nn insa etmek icin gerekli olan bilesenleri tanimla
       super(NeuralNetwork, self).__init__()

       self.flatten = nn.Flatten() # elimizde bulunan goruntuleri vektor haline cevirelim (1D)

       self.fc1 = nn.Linear(28*28, 128) # ilk tam bagli katmani olustur: 784 = input size, 128 = output size

       self.relu = nn.ReLU() # aktivasyon fonksiyonu olustur

       self.fc2 = nn.Linear(128, 64) # ikinci tam bagli katmani olustur

       self.fc3 = nn.Linear(64, 10) # cıktı katmani olustur: 10 zorunlu (0-9 etiketleri)

    def forward(self, x): # forward propagation: giris olarak x = goruntu alsin
        
        x = self.flatten(x) # initial x = 28*28 lik bir goruntu -> duzlestir 784 vektor haline getir
        x = self.fc1(x) # birinci bagli katman
        x = self.relu(x) # aktivasyon fonk
        x = self.fc2(x) # ikinci bagli katman
        x = self.relu(x) # aktivasyon fonk
        x = self.fc3(x) # output katmani

        return x # modelimizin ciktisini return edelim

# create model and compile
# model = NeuralNetwork()

# loss fonk ve opt algo belirle
define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(), # multiclass classification problems loss function
    optim.Adam(model.parameters(), lr = 0.001) # update weights with adam
)

# %% train
def train_model(model, train_loader, criterion, optimizer, epochs = 10):

    model.train() # modelimizi egitim moduna alalim
    train_losses = [] # her bir epoch sonucunda elde edilen loss degerlerini saklamak icin bir liste

    for epoch in range(epochs): # belirtilen epoch sayisi kadar egitim yapalim
        total_loss = 0 # toplam kayip degeri

        for images, labels in train_loader: # tum egitim verileri uzerinde iterasyon gerceklestir
            images, labels =  images.to(device), labels.to(device) # verileri cihaza tasi

            optimizer.zero_grad() # gradyanlari sifirla
            predictions = model(images) # modeli uygula, forward prop.
            loss = criterion(predictions, labels) # loss hesaplama -> y_prediction ile y_real
            loss.backward() # geri yayilim yani gradyan hesaplama
            optimizer.step() # update weights

            total_loss = total_loss + loss.item()

        avg_loss = total_loss / len(train_loader) # ortalama kayip hesaplama
        train_losses.append(avg_loss)
        print(f"Epoch: {epoch+1}/{epochs}, Loss: {avg_loss:.3f}")

    # loss graph
    plt.figure()
    plt.plot(range(1, epochs + 1), train_losses, marker = "o", linestyle = "-", label = "Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()   
# %% test
def test_model(model, test_loader):
    model.eval() # modelimizi degerlendirme moduna al
    correct = 0 # dogru tahmin sayaci
    total = 0 # toplam veri sayaci

    with torch.no_grad(): # gradya hesaplama gereksiz oldugundan kapattik
        for images, labels in test_loader: # test veri kumesini donguye al
            images, labels = images.to(device), labels.to(device) # verileri cihaza tasi
            predictions = model(images)
            _, predicted = torch.max(predictions, 1) # en yuksek olasilikli sinifin etiketini bul

            total += labels.size(0) # toplam veri sayisini guncelle
            correct += (predicted == labels).sum().item() # dogru tahminleri say

    print(f"Test Accuracy: {100*correct/total:.3f}%")        

# test_model(model,test_loader)

# %% main

if __name__ == "__main__":
    train_loader, test_loader = get_data_loaders() # veri yükleyicilerini al
    visualize_samples(train_loader, 5)
    model = NeuralNetwork().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model, train_loader, criterion, optimizer)
    test_model(model, test_loader)