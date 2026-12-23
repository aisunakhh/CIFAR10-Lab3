from pathlib import Path
import json, math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
from sklearn.model_selection import train_test_split

root=Path('/content/cifar_lab')
root.mkdir(exist_ok=True)
keras.utils.set_random_seed(42)
if tf.config.list_physical_devices('GPU'):
    keras.mixed_precision.set_global_policy('mixed_float16')
(x,y),(xt,yt)=keras.datasets.cifar10.load_data()
y=y.ravel()
yt=yt.ravel()
tr,va=train_test_split(np.arange(len(y)),test_size=5000,stratify=y,random_state=42)
names='airplane automobile bird cat deer dog frog horse ship truck'.split()
(root/'class_labels.json').write_text(json.dumps(dict(enumerate(names)),indent=2))

def augment(image,label):
    image=tf.image.random_flip_left_right(image)
    image=tf.image.random_crop(tf.pad(image,[[4,4],[4,4],[0,0]],'REFLECT'),[32,32,3])
    return image,label

def batches(ids,train=False,aug=False):
    ds=tf.data.Dataset.from_tensor_slices((x[ids],y[ids]))
    if train:
        ds=ds.shuffle(45000,seed=42)
    if aug:
        ds=ds.map(augment,num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(128).prefetch(tf.data.AUTOTUNE)

def conv(t,width,stride=1):
    t=L.Conv2D(width,3,strides=stride,padding='same',use_bias=False,kernel_initializer='he_normal')(t)
    return L.BatchNormalization()(t)

def network(deep):
    inputs=keras.Input((32,32,3),dtype='uint8')
    t=L.Rescaling(1/255.)(inputs)
    if deep:
        norm=L.Rescaling(4.,offset=-2.)
        t=L.Activation('relu')(conv(norm(t),64))
        for stage,width in enumerate([64,128,256]):
            for block in range(3):
                stride=2 if stage and block==0 else 1
                shortcut=t
                if stride==2:
                    shortcut=L.BatchNormalization()(L.Conv2D(width,1,strides=2,use_bias=False)(t))
                branch=L.Activation('relu')(conv(t,width,stride))
                branch=conv(branch,width)
                t=L.Activation('relu')(L.Add()([branch,shortcut]))
        t=L.GlobalAveragePooling2D()(t)
    else:
        for width in [32,64,128]:
            t=L.Conv2D(width,3,padding='same',activation='relu')(t)
            t=L.MaxPooling2D()(t)
        t=L.Dense(128,activation='relu')(L.Flatten()(t))
    return keras.Model(inputs,L.Dense(10,activation='softmax',dtype='float32')(t))

val=batches(va)
for deep in [False,True]:
    name='residual' if deep else 'baseline'
    model=network(deep)
    epochs=80 if deep else 12
    if deep:
        lr=keras.optimizers.schedules.CosineDecay(0.00015,math.ceil(len(tr)/128)*(epochs-3),alpha=.01,warmup_target=.0015,warmup_steps=3*math.ceil(len(tr)/128))
        optimizer=keras.optimizers.AdamW(lr,weight_decay=.025)
        optimizer.exclude_from_weight_decay(var_names=['bias','beta','gamma'])
    else:
        optimizer=keras.optimizers.Adam(.001)
    model.compile(optimizer,'sparse_categorical_crossentropy',metrics=['accuracy'])
    callbacks=[keras.callbacks.ModelCheckpoint(str(root/(name+'.keras')),monitor='val_accuracy',mode='max',save_best_only=True),keras.callbacks.CSVLogger(str(root/(name+'.csv')))]
    model.fit(batches(tr,True,deep),validation_data=val,epochs=epochs,callbacks=callbacks,verbose=2)
