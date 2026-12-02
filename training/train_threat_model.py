"""Train the THREAT SCAN AI threat model (pistol, knife + look-alike objects) and export it for the website.

Steps
1. Download the dataset (CC BY 4.0, University of Granada):
     git clone --filter=blob:none --no-checkout --depth 1 https://github.com/ari-dasci/OD-WeaponDetection wd
     cd wd && git sparse-checkout set --no-cone "Weapons and similar handled objects/Sohas_weapon-Detection-YOLOv5/" && git checkout
2. pip install ultralytics onnx onnxslim
3. python train_threat_model.py path/to/wd
   On a laptop CPU this takes a few hours. On a free Google Colab GPU it takes about 15 minutes
   (then use more data: FRACTION = 1.0, EPOCHS = 60, FREEZE = None).
4. Copy threat.onnx into ../models/ and update ../models/models.json (sha256) before deploying.

Stage 2 (used for the website model): fine-tune best.pt for 5 more epochs (lr0=0.003) on 2,400 of the
Sohas images plus about 1,600 "background" photos with an EMPTY label file (pens, keys, tools, watches, phones,
cups, laptops ... from the same repository's "Knife classification" folder). Background photos teach the model
that these objects are not weapons and cut false alarms on pens and keys a lot.

Classes: 0 pistol, 1 smartphone, 2 knife, 3 purse, 4 banknote, 5 card.
Only pistol and knife raise an alarm. The other four are look-alike objects that teach the model what is NOT a weapon.
"""
import os, sys, subprocess
from ultralytics import YOLO

EPOCHS, IMGSZ, FRACTION, FREEZE = 12, 416, 0.6, 10   # settings used for the current website model (CPU training)

root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'wd')
base = os.path.join(root, 'Weapons and similar handled objects', 'Sohas_weapon-Detection-YOLOv5', 'obj_train_data')
work = os.path.abspath('data'); os.makedirs(work, exist_ok=True)
for split, name in (('train', 'train.txt'), ('test', 'val.txt')):
    files = sorted(os.listdir(os.path.join(base, 'images', split)))
    open(os.path.join(work, name), 'w').write('\n'.join(os.path.join(base, 'images', split, f) for f in files))
yaml = os.path.join(work, 'threat.yaml')
open(yaml, 'w').write(f"path: {work}\ntrain: train.txt\nval: val.txt\nnames:\n  0: pistol\n  1: smartphone\n  2: knife\n  3: purse\n  4: banknote\n  5: card\n")

model = YOLO('yolo11n.pt')   # COCO pretrained start point
model.train(data=yaml, epochs=EPOCHS, imgsz=IMGSZ, batch=16, fraction=FRACTION, freeze=FREEZE,
            close_mosaic=3, cos_lr=True, plots=False, project='runs', name='threat', exist_ok=True)
best = YOLO('runs/threat/weights/best.pt')
print(best.val(data=yaml, imgsz=IMGSZ, plots=False).box.ap50)
onnx = best.export(format='onnx', imgsz=IMGSZ, simplify=True, opset=17)
# weights stored as 16 bit (half the download), maths still in 32 bit so every browser can run it
subprocess.check_call([sys.executable, os.path.join(os.path.dirname(__file__), 'half_store.py'), onnx, 'threat.onnx'])
print('Wrote threat.onnx')
