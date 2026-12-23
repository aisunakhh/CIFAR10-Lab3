from pathlib import Path
import json, shutil, zipfile
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
root=Path('/content/cifar_lab')
(x,y),(xt,yt)=keras.datasets.cifar10.load_data()
y=y.ravel()
tr,va=train_test_split(np.arange(len(y)),test_size=5000,stratify=y,random_state=42)
names=list(json.loads((root/'class_labels.json').read_text()).values())
models=['baseline','residual']
hist={k:pd.read_csv(root/(k+'.csv')) for k in models}
best=max(models,key=lambda k:hist[k].val_accuracy.max())
shutil.copyfile(root/(best+'.keras'),root/'model.keras')
model=keras.models.load_model(root/'model.keras',compile=False)
p=model.predict(x[va],batch_size=128,verbose=0).argmax(1)
t=y[va]
cm=confusion_matrix(t,p)
pr,re,f1,_=precision_recall_fscore_support(t,p,average='macro',zero_division=0)
acc=accuracy_score(t,p)
test=accuracy_score(yt.ravel(),model.predict(xt,batch_size=128,verbose=0).argmax(1))
print('SELECTED',best,'VALIDATION',acc,'TEST',test)
rng=np.random.default_rng(42)
def page(title):
    fig=plt.figure(figsize=(8.27,11.69)); fig.suptitle(title,x=.08,y=.965,ha='left',fontsize=19,color='#143754'); return fig
def paragraph(fig,y,text):
    fig.text(.08,y,text,va='top',fontsize=10,linespacing=1.55)
def gallery(fig,ids,labels,images,top):
    for j,i in enumerate(ids):
        ax=fig.add_axes([.08+(j%4)*.22,top-(j//4)*.13,.17,.095]); ax.imshow(images[i]); ax.axis('off'); ax.set_title(labels(i),fontsize=8)
with PdfPages(root/'report.pdf') as pdf:
    fig=page('01   Data and experiment design')
    paragraph(fig,.91,'CIFAR-10 contains 60,000 RGB images of size 32 × 32. A stratified split (seed 42)\nuses 4,500 training and 500 validation images per class. The official test split adds\n1,000 per class. Each network rescales 8-bit inputs to [0, 1] internally.')
    paragraph(fig,.77,'Baseline: three Conv–ReLU–MaxPool stages (32, 64, 128 filters), flatten, a 128-unit\ndense layer and a 10-class softmax. Adam, learning rate 0.001, 12 epochs.\nResidual CNN: a 64-filter stem and three stages of three two-convolution blocks\n(64, 128, 256 filters), batch normalization, shortcut additions, global average pooling\nand softmax. Horizontal flips and reflected, shifted crops augment training images.\nAdamW warms up to 0.0015 in three epochs, then follows cosine decay for 77 epochs.\nBoth use batch size 128 and sparse categorical cross-entropy. Checkpoint selection\nuses validation accuracy. The official test set is evaluated after selection.')
    paragraph(fig,.52,'Twelve training examples with ground-truth labels')
    gallery(fig,rng.choice(tr,12,replace=False),lambda i:names[y[i]],x,.38);pdf.savefig(fig);plt.close(fig)
    fig=page('02   Training and model selection')
    for j,k in enumerate(models):
        h=hist[k]; b=h.val_accuracy.idxmax()
        paragraph(fig,.90-.40*j,f'{k.title()}   |   Best validation accuracy {h.val_accuracy[b]:.2%} at epoch {b+1}')
        for a,key in enumerate(['accuracy','loss']):
            ax=fig.add_axes([.10+.47*a,.64-.40*j,.34,.18]);ax.plot(h.epoch+1,h[key],label='Training');ax.plot(h.epoch+1,h['val_'+key],label='Validation');ax.legend(fontsize=8);ax.set_xlabel('Epoch');ax.set_ylabel(key.title());ax.grid(alpha=.2)
    gap=hist[best].accuracy.iloc[-1]-hist[best].val_accuracy.iloc[-1]
    paragraph(fig,.16,f'Selected model: {best}. Final training minus validation accuracy: {gap:+.1%}.\nA positive gap is consistent with overfitting. Augmentation makes training images\nharder, so the gap also reflects different input conditions.')
    pdf.savefig(fig);plt.close(fig)
    fig=page('03   Generalization and errors')
    paragraph(fig,.91,f'Validation accuracy {acc:.2%}   |   Macro precision {pr:.3f}   |   Recall {re:.3f}   |   F1 {f1:.3f}\nOfficial test accuracy {test:.2%} (10,000 images). Instructor hidden-set accuracy is unknown.')
    ax=fig.add_axes([.22,.535,.57,.28]);ax.imshow(cm,cmap='Blues');ax.set_xticks(range(10),names,rotation=40,ha='right',fontsize=7);ax.set_yticks(range(10),names,fontsize=7);ax.set_xlabel('Predicted');ax.set_ylabel('True')
    for i,j in np.ndindex(cm.shape): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=6,color='white' if cm[i,j]>250 else 'black')
    off=cm.copy();np.fill_diagonal(off,0);i,j=np.unravel_index(off.argmax(),off.shape)
    paragraph(fig,.45,f'Most frequent error: {names[i]} predicted as {names[j]} ({off[i,j]} images).\nValidation examples below show true label → prediction.')
    right=np.flatnonzero(t==p);wrong=np.flatnonzero(t!=p);n=min(6,len(wrong));ids=np.r_[right[:12-n],wrong[:n]]
    gallery(fig,ids,lambda i:names[t[i]]+' → '+names[p[i]],x[va],.30);pdf.savefig(fig);plt.close(fig)
(root/'predict.py').write_text('''from pathlib import Path
import json
import numpy as np
from PIL import Image
from tensorflow import keras

def predict(image_path):
    root = Path(__file__).resolve().parent
    with Image.open(image_path) as image:
        if image.size != (32, 32):
            raise ValueError("Expected a 32 by 32 pixel image")
        pixels = np.asarray(image.convert("RGB"))[None]
    model = keras.models.load_model(root / "model.keras", compile=False)
    labels = json.loads((root / "class_labels.json").read_text())
    return labels[str(int(model.predict(pixels, verbose=0).argmax()))]

if __name__ == "__main__":
    import sys
    print(predict(sys.argv[1]))
''')
with zipfile.ZipFile('/content/CIFAR10_Lab3.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['model.keras','class_labels.json','report.pdf','predict.py','baseline.csv','residual.csv']: z.write(root/name,name)
    for name in ['train_cifar_lab.py','evaluate_cifar_lab.py']: z.write('/content/'+name,name)
print('ZIP ready')
