# Assignment 1 – Neurala nätverk från grunden till GPU

Uppgiften bygger upp förståelse för artificiella neurala nätverk steg för steg: från en enskild neuron i ren Python, via lager i NumPy, till träning av MLP:er och transfer learning i PyTorch.

## Upplägg och tanke bakom strukturen

Delarna är medvetet ordnade för att visa en utvecklingskurva. I del 1 hålls implementationen enkel utan optimering — syftet är att bygga grundförståelse. I del 2 introduceras tekniker som förbättrar nätverket (augmentation, dropout, weight decay m.m.), och i del 3 tillämpas dessa kunskaper i ett mer verkligt experiment med transfer learning och utförligare resultatanalys.

Tidigare delar har inte korrigerats i efterhand, just för att progressionen ska synas.

## Innehåll

### Del 1 – Neuroner och lager (`del1_neuroner_och_lager/`)

| Notebook | Beskrivning |
|----------|-------------|
| A1 – Manuell Neuron Python | Implementerar en neuron med ren Python och `math` |
| A2 – Neuron NumPy Dot Product | Samma neuron, men med NumPys dot product |
| B – ANN Lager NumPy | Bygger ett helt lager av neuroner i NumPy |
| C – ANN MLP PyTorch MNIST | Tränar ett MLP-nätverk på MNIST med PyTorch |
| D – ANN MLP PyTorch CUDA MNIST | Samma MLP, men med CUDA-acceleration |

Inga optimeringsmetoder används i denna del — fokus ligger på att förstå grunderna.

### Del 2 – Power-ups (`del2_power_ups/`)

Utforskar tekniker som förbättrar träning: data augmentation, dropout, weight decay och djupare CNN-arkitekturer. Alla experiment jämförs i en resultattabell.

### Del 3 – Transfer learning (`del3_transfer_learning/`)

Använder en förtränad ResNet-50 för bildklassificering (Oxford-IIIT Pet) med fine-tuning, TensorBoard-loggning och utförlig resultatanalys inklusive confusion matrix och classification report.

## Reflektioner

- **Del 2:** I efterhand uppmärksammades att modell, data augmentation och regularisering ändrades samtidigt mellan experiment, vilket gör det svårt att isolera effekten av varje enskild förändring. En förbättring vore att använda hyperparameter tuning där bara en variabel ändras åt gången (t.ex. learning rate, sedan dropout, sedan batch size).
- **Del 3:** Här läggs störst fokus på att genomföra ett mer verkligt experiment med tydligare resultatanalys och jämförelse mellan en scratch-CNN och transfer learning med ResNet-50.

## Kom igång

### Krav

- Python 3.10+
- CUDA-kompatibel GPU (valfritt, krävs för notebook D)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

Starta sedan Jupyter:

```bash
jupyter notebook
```
