"""Train and compare baseline and optimized Keras CNNs."""
import json
import shutil
import time
import hashlib
from urllib.request import urlretrieve
from PIL import Image
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from .runtime import tf
from .data import ART, CACHE, LABELS, SIZE, load_data


def dataset(x,y,training=False,augment=False):
    ds=tf.data.Dataset.from_tensor_slices((x,y))
    if training:
        ds=ds.shuffle(len(y),seed=42,reshuffle_each_iteration=True)
    if training and augment:
        def transform(image,label):
            image=tf.image.random_flip_left_right(image)
            image=tf.image.random_crop(image,(60,60,3))
            image=tf.image.resize(image,(SIZE,SIZE))
            image=tf.clip_by_value(tf.image.random_brightness(image,.12),0.,1.)
            return image,label
        ds=ds.map(transform,num_parallel_calls=1)
    options=tf.data.Options()
    options.threading.private_threadpool_size=2
    options.threading.max_intra_op_parallelism=1
    return ds.batch(32).with_options(options).prefetch(1)


def build_model(optimized=False):
    layers=tf.keras.layers
    inputs=layers.Input((SIZE,SIZE,3))
    x=inputs
    for filters in (24,48,96):
        x=layers.Conv2D(filters,3,padding="same",use_bias=not optimized)(x)
        if optimized: x=layers.BatchNormalization()(x)
        x=layers.Activation("relu")(x)
        x=layers.MaxPooling2D()(x)
    x=layers.GlobalAveragePooling2D()(x)
    x=layers.Dense(64,activation="relu")(x)
    if optimized: x=layers.Dropout(.3)(x)
    outputs=layers.Dense(len(LABELS),activation="softmax")(x)
    return tf.keras.Model(inputs,outputs)


def fit(name,train,val,optimized,learning_rate):
    tf.keras.utils.set_random_seed(42)
    model=build_model(optimized)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy",mode="max",
                  patience=6,restore_best_weights=True)]
    if optimized:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",factor=.5,patience=3,min_lr=1e-6))
    start=time.perf_counter()
    history=model.fit(dataset(*train,training=True,augment=optimized),
                      validation_data=dataset(*val),epochs=25,callbacks=callbacks,verbose=2)
    history={k:[float(v) for v in values] for k,values in history.history.items()}
    best=max(history["val_accuracy"])
    path=CACHE/(name+".keras")
    model.save(path)
    return {"optimized":optimized,"learning_rate":learning_rate,"best_val_accuracy":best,
            "seconds":round(time.perf_counter()-start,2),"history":history}


MOBILE_URL=("https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/"
            "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5")
MOBILE_SHA="f8aff69536bd77a692c594f559c798c19bf7f3f36668fc9fa00b21c6aab4797c"

def mobile_backbone():
    path=CACHE/"mobilenet-v2.h5"
    if not path.exists():
        partial=path.with_suffix(".part")
        urlretrieve(MOBILE_URL,partial); partial.replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=MOBILE_SHA:
            raise ValueError("MobileNetV2 weights checksum mismatch.")
    base=tf.keras.applications.MobileNetV2(input_shape=(SIZE,SIZE,3),include_top=False,
                                            weights=None,pooling="avg")
    base.load_weights(path)
    base.trainable=False
    return base

def augmented_images(images,seed):
    """Create repeatable training-only crops, flips and brightness changes."""
    rng=np.random.default_rng(seed)
    result=[]
    for array in images:
        image=Image.fromarray(np.rint(array*255).astype("uint8"))
        left,top=rng.integers(0,5,size=2)
        image=image.crop((int(left),int(top),int(left)+60,int(top)+60)).resize(
            (SIZE,SIZE),Image.Resampling.BILINEAR)
        if rng.random()<.5: image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        result.append(np.clip(np.asarray(image,dtype=np.float32)/255.+rng.uniform(-.06,.06),0,1))
    return np.stack(result)

def embeddings(base,images):
    return np.concatenate([base(images[i:i+32]*2-1,training=False).numpy()
                           for i in range(0,len(images),32)])

def fit_transfer(name,base,train_features,val_features,learning_rate):
    tf.keras.utils.set_random_seed(42)
    head=tf.keras.Sequential([
        tf.keras.layers.Input((1280,)),tf.keras.layers.BatchNormalization(momentum=.9),
        tf.keras.layers.Dense(128,activation="relu"),tf.keras.layers.Dropout(.3),
        tf.keras.layers.Dense(len(LABELS),activation="softmax")],name="classification_head")
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                 loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy",mode="max",
                   patience=6,restore_best_weights=True),
               tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,
                   patience=3,min_lr=1e-6)]
    start=time.perf_counter()
    hist=head.fit(dataset(*train_features,training=True),validation_data=dataset(*val_features),
                  epochs=25,callbacks=callbacks,verbose=2)
    history={k:[float(v) for v in values] for k,values in hist.history.items()}
    inputs=tf.keras.layers.Input((SIZE,SIZE,3))
    scaled=tf.keras.layers.Rescaling(2,offset=-1)(inputs)
    output=head(base(scaled,training=False))
    model=tf.keras.Model(inputs,output)
    model.save(CACHE/(name+".keras"))
    return {"optimized":True,"backbone":"ImageNet MobileNetV2, frozen",
            "learning_rate":learning_rate,"best_val_accuracy":max(history["val_accuracy"]),
            "seconds":round(time.perf_counter()-start,2),"history":history}


def probabilities(model,x):
    return np.concatenate([model(x[i:i+64],training=False).numpy() for i in range(0,len(x),64)])


def evaluate(model,x,y):
    scores=probabilities(model,x)
    predicted=scores.argmax(1)
    report=classification_report(y,predicted,labels=list(range(len(LABELS))),
                                 target_names=LABELS,output_dict=True,zero_division=0)
    return {"accuracy":float(np.mean(predicted==y)),
            "per_class":{k:report[k] for k in LABELS},
            "confusion_matrix":confusion_matrix(y,predicted,labels=list(range(len(LABELS)))).tolist()},scores


def plots(configs,metrics,scores,x,y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,row in configs.items():
        h=row["history"]
        for ax,key in zip(axes,("loss","accuracy")):
            ax.plot(h[key],label=name+" train")
            ax.plot(h["val_"+key],linestyle="--",label=name+" validation")
    for ax,key in zip(axes,("loss","accuracy")):
        ax.set(xlabel="Epoch",ylabel=key); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ART/"training-curves.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    im=ax.imshow(metrics["confusion_matrix"],cmap="Blues")
    ax.set(xticks=range(5),yticks=range(5),xticklabels=LABELS,yticklabels=LABELS,
           xlabel="Predicted",ylabel="Actual",title="Improved model test confusion")
    for i,row in enumerate(metrics["confusion_matrix"]):
        for j,value in enumerate(row): ax.text(j,i,str(value),ha="center",va="center")
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(ART/"confusion.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    aucs={}
    for i,label in enumerate(LABELS):
        fpr,tpr,_=roc_curve(y==i,scores[:,i])
        area=float(auc(fpr,tpr)); aucs[label]=area
        ax.plot(fpr,tpr,label=f"{label} AUC {area:.3f}")
    ax.plot([0,1],[0,1],"k--",linewidth=1)
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title="One-vs-rest ROC")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(ART/"roc.png",dpi=150); plt.close(fig)
    return aucs


def main():
    ART.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    x,y,splits,records,manifest=load_data()
    train=(x[splits["train"]],y[splits["train"]])
    val=(x[splits["validation"]],y[splits["validation"]])
    test=(x[splits["test"]],y[splits["test"]])
    (ART/"dataset-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    configs={}
    print("Training baseline",flush=True)
    configs["baseline"]=fit("baseline",train,val,False,.001)
    print("Extracting pretrained features",flush=True)
    base=mobile_backbone()
    augmented=[train[0],augmented_images(train[0],42),augmented_images(train[0],43)]
    features=embeddings(base,np.concatenate(augmented))
    train_features=(features,np.tile(train[1],len(augmented)))
    val_features=(embeddings(base,val[0]),val[1])
    for name,lr in (("optimized-lr001",.001),("optimized-lr0003",.0003)):
        print("Training",name,flush=True)
        configs[name]=fit_transfer(name,base,train_features,val_features,lr)
    selected=max((n for n in configs if configs[n]["optimized"]),
                 key=lambda n:configs[n]["best_val_accuracy"])
    shutil.copyfile(CACHE/"baseline.keras",ART/"baseline.keras")
    shutil.copyfile(CACHE/(selected+".keras"),ART/"waste-cnn.keras")
    baseline=tf.keras.models.load_model(ART/"baseline.keras")
    model=tf.keras.models.load_model(ART/"waste-cnn.keras")
    base_metrics,_=evaluate(baseline,*test)
    metrics,scores=evaluate(model,*test)
    aucs=plots(configs,metrics,scores,*test)
    errors=[]
    for i in np.flatnonzero(scores.argmax(1)!=test[1])[:8]:
        source=int(splits["test"][i])
        errors.append({"test_position":int(i),"source":records[source]["name"],
                       "actual":LABELS[int(test[1][i])],"predicted":LABELS[int(scores[i].argmax())],
                       "score":float(scores[i].max())})
    from PIL import Image
    sample_dir=ART/"demo-samples"; sample_dir.mkdir(exist_ok=True)
    for i,label in enumerate(LABELS):
        pos=int(np.flatnonzero(test[1]==i)[0])
        Image.fromarray(np.rint(test[0][pos]*255).astype("uint8")).save(sample_dir/(label+".png"))
    if errors:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,4,figsize=(10,5))
        for ax,row in zip(axes.flat,errors):
            ax.imshow(test[0][row["test_position"]])
            ax.set_title(row["actual"]+" → "+row["predicted"],fontsize=9); ax.axis("off")
        fig.subplots_adjust(hspace=.5,wspace=.15)
        fig.savefig(ART/"failure-examples.png",dpi=150); plt.close(fig)
    result={"configs":configs,"selected":selected,"baseline_test":base_metrics,
            "optimized_test":metrics,"roc_auc":aucs,"failure_examples":errors}
    (ART/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print("Selected",selected,"test accuracy",metrics["accuracy"],"baseline",base_metrics["accuracy"],flush=True)


if __name__=="__main__":
    main()
