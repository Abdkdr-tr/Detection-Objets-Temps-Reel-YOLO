import cv2
from ultralytics import YOLO
import os
import sys

def main() :
    # CONFIGURATION
    # Source vidéo : adresse RTSP de la caméra IP, fichier vidéo, ou 0 pour la webcam.
    # Elle est lue dans la variable d'environnement CAMERA_URL ou en argument :
    #   python detection_v2_tracking.py "rtsp://utilisateur:motdepasse@IP_CAMERA:554/flux"
    # (si le mot de passe contient un caractère spécial, l'encoder : * => %2A)
    CAMERA_URL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAMERA_URL", "0")

    # train()

    work(CAMERA_URL)


def train() :
    if os.path.exists("./coco8/labels/val.cache") :
        os.remove("./coco8/labels/val.cache")
    if os.path.exists("./coco8/labels/train.cache") :
        os.remove("./coco8/labels/train.cache")

    # Charger un modèle YOLO pré-entraîné (ici YOLOv8n pour la vitesse)
    model_train = YOLO("yolov8m.yaml").load("yolov8m.pt")  # Téléchargé automatiquement si absent
    # Entrainer le modèle sur celui de COCO8
    model_train.train(data="coco8.yaml",
                epochs=100,
                patience=15,            # Si ne s'améliore pas pendant 15 epochs, s'arrête tout seul
                imgsz=640,              # Taille de l'image
                project="",             # Dossier de sortie
                name="train",           # Nom de l'entrainement
                exist_ok=True           # Écraser si déjà existant
                )

    # Exporter le modele au format ONNX
    model_train.export(format="onnx", simplify=False)


def categories() :
    obj = {
        0 : "person",
        1 : "bicycle",
        2 : "car",
        3 : "motorcycle",
        4 : "airplane",
        5 : "bus",
        6 : "train",
        7 : "truck",
        8 : "boat",
        9 : "traffic light",
        10 : "fire hydrant",
        11 : "stop sign",
        12 : "parking meter",
        13 : "bench",
        14 : "bird",
        15 : "cat",
        16 : "dog",
        17 : "horse",
        18 : "sheep",
        19 : "cow",
        20 : "elephant",
        21 : "bear",
        22 : "zebra",
        23 : "giraffe",
        24 : "backpack",
        25 : "umbrella",
        26 : "handbag",
        27 : "tie",
        28 : "suitcase",
        29 : "frisbee",
        30 : "skis",
        31 : "snowboard",
        32 : "sports ball",
        33 : "kite",
        34 : "baseball bat",
        35 : "baseball glove",
        36 : "skateboard",
        37 : "surfboard",
        38 : "tennis racket",
        39 : "bottle",
        40 : "wine glass",
        41 : "cup",
        42 : "fork",
        43 : "knife",
        44 : "spoon",
        45 : "bowl",
        46 : "banana",
        47 : "apple",
        48 : "sandwich",
        49 : "orange",
        50 : "broccoli",
        51 : "carrot",
        52 : "hot dog",
        53 : "pizza",
        54 : "donut",
        55 : "cake",
        56 : "chair",
        57 : "couch",
        58 : "potted plant",
        59 : "bed",
        60 : "dining table",
        61 : "toilet",
        62 : "tv",
        63 : "laptop",
        64 : "mouse",
        65 : "remote",
        66 : "keyboard",
        67 : "cell phone",
        68 : "microwave",
        69 : "oven",
        70 : "toaster",
        71 : "sink" ,
        72 : "refrigerator",
        73 : "book",
        74 : "clock",
        75 : "vase",
        76 : "scissors",
        77 : "teddy bear",
        78 : "hair drier",
        79 : "toothbrush"
    }
    return obj

def work(CAMERA_URL) :
    objet = categories()
    modele = "./runs/detect/train/weights/best.pt"
    model = YOLO(modele if os.path.exists(modele) else "yolov8m.pt")
    
    # On initalise les variables pour garder la catégorie de véhicule la plus présente dans l'image
    box_dico = dict()

    if os.path.exists("./detected.csv"):
        os.remove("./detected.csv")

    with open("./detected.csv", "w") as f:
        # Boucle de lecture et de détection d'objets
        for result in model.track(source=CAMERA_URL, show=True, tracker="bytetrack.yaml"):
            for box in result.boxes:
                box_id = int(box.cls[0])
                categorie = objet[box_id]

                if box.id != None :
                    id = int(box.id[0])

                if box.conf[0] >= 0.7  and box.id != None :
                    if categorie not in box_dico :
                        box_dico[categorie] = [1, [id]]
                    elif categorie in box_dico and id not in box_dico[categorie][1] :
                        box_dico[categorie][0] += 1
                        box_dico[categorie][1].append(id)

                
            # Quitter avec la touche 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        for obj,nbr in box_dico.items() :
            f.write(f"{obj} : {nbr[0]}\n")

if __name__ == "__main__":
    main()
