import cv2
from ultralytics import YOLO
import os
import sys

# CONFIGURATION
# Source vidéo : adresse RTSP de la caméra IP, fichier vidéo, ou 0 pour la webcam.
# Elle est lue dans la variable d'environnement CAMERA_URL ou en argument :
#   python detection_v1_opencv.py "rtsp://utilisateur:motdepasse@IP_CAMERA:554/flux"
# (si le mot de passe contient un caractère spécial, l'encoder : * => %2A)
CAMERA_URL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAMERA_URL", "0")
if CAMERA_URL.isdigit():
    CAMERA_URL = int(CAMERA_URL)

# Modèle entraîné s'il existe, sinon modèle YOLO pré-entraîné (téléchargé automatiquement)
MODELE = "./runs/detect/train/weights/best.pt" if os.path.exists("./runs/detect/train/weights/best.pt") else "yolov8n.pt"

'''
# Charger un modèle YOLO pré-entraîné (ici YOLOv8n pour la vitesse)
model_train = YOLO("yolov8n.yaml").load("yolov8n.pt")  # Téléchargé automatiquement si absent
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
model_train.export(format="onnx", simplify=False)'''

model = YOLO(MODELE)


# Connexion à la caméra
direct = cv2.VideoCapture(CAMERA_URL)

if not direct.isOpened():
    print("=== Impossible de se connecter à la caméra IP. ===")
    exit()

print("=== Connexion réussie. Détection en cours... ===")

# On initalise les variables pour garder la catégorie de véhicule la plus présente dans l'image
box_dico = dict()
objet = {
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

if os.path.exists("./detected.csv"):
    os.remove("./detected.csv")

with open("./detected.csv", "w") as f:
    # Boucle de lecture et de détection d'objets
    while True:
        ret, frame = direct.read()
        if not ret:
            print("!!! Perte du flux vidéo !!!")
            print("=== Reconnexion à la caméra ===")
            direct.release()
            direct = cv2.VideoCapture(CAMERA_URL)
            continue

        # Détection YOLO
        results = model(frame, stream=True)  # stream=True pour traiter image par image

        # Affichage des résultats
        for result in results:
            annotated_frame = result.plot()  # Dessine les boîtes et labels

            cv2.imshow("YOLO", annotated_frame)

            for box in result.boxes:
                box_id = int(box.cls[0])

                if box.conf[0] >= 0.8 :
                    if objet[box_id] not in box_dico :
                        box_dico[objet[box_id]] = 1
                    else :
                        box_dico[objet[box_id]] += 1
                
        # Quitter avec la touche 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for obj,nbr in box_dico.items() :
        f.write(f"{obj} : {nbr}\n")

    # Libération des ressources
    direct.release()
    cv2.destroyWindow("YOLO")
