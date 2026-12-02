# Détection et comptage d'objets en temps réel (YOLO + OpenCV)

> Projet réalisé au cours de mon stage de développeur chez **Scheidt & Bachmann France** (juillet-août 2026), dans le cadre de ma deuxième année de BUT en Informatique (IUT de Villetaneuse).

Le programme se connecte à une **caméra IP** par son flux **RTSP** et affiche la vidéo en direct en **encadrant les objets détectés** : personnes, voitures, camions, etc. Il **compte chaque objet une seule fois** et écrit le bilan dans un fichier. Pour une entreprise qui équipe des parkings, cela permet de savoir combien de véhicules passent, et de quel type, sans dépendre uniquement des capteurs des barrières.

![Schéma de fonctionnement](docs/schema-fonctionnement.png)

## Les deux versions

| | `detection_v1_opencv.py` | `detection_v2_tracking.py` |
|---|---|---|
| Lecture du flux | OpenCV (`VideoCapture`) image par image | Mode **track** de YOLO (suivi ByteTrack) |
| Perte du flux | **Reconnexion automatique** : environ 1 s d'image figée au lieu d'un plantage | Gérée par Ultralytics |
| Comptage | Compte à chaque image, donc **des doublons** | **Un identifiant unique par objet**, donc chaque objet n'est compté qu'une fois |
| Latence | Plus de 30 s de décalage | Beaucoup plus fluide |

### Problèmes rencontrés et solutions

- **La caméra décrochait** au bout d'une à deux minutes. Plutôt que de chercher la cause sans fin, j'ai traité la conséquence : le programme se reconnecte tout seul (v1).
- **La latence** passait de ~2 s (dans VLC) à plus de 30 s dans le programme. Le mode `track` de YOLO, conçu pour la vidéo, a réglé ce problème (v2).
- **Le comptage en double** : une même voiture était comptée sur chaque image. Le mode `track` donne un **identifiant unique** à chaque objet, que je mémorise par catégorie. Un objet déjà vu n'est plus recompté.

## Exemple de sortie

`detected.csv` (voir [`exemple_detected.csv`](exemple_detected.csv)) :

```
car : 7
truck : 1
person : 5
```

## Lancer le projet

```bash
pip install -r requirements.txt

# Webcam de l'ordinateur (par défaut)
python detection_v2_tracking.py

# Une vidéo
python detection_v2_tracking.py ma_video.mp4

# Une caméra IP (RTSP)
python detection_v2_tracking.py "rtsp://utilisateur:motdepasse@IP_CAMERA:554/flux"
# ou bien : export CAMERA_URL="rtsp://..."
```

Appuyez sur `q` pour arrêter. Le bilan est alors écrit dans `detected.csv`.

Sans modèle entraîné (`runs/detect/train/weights/best.pt`), le programme utilise un modèle YOLOv8 pré-entraîné sur COCO (80 classes). Ultralytics le télécharge automatiquement.

**Astuce** : avant de lancer le programme, testez l'adresse RTSP dans **VLC** (*Média > Ouvrir un flux réseau*). Si VLC n'affiche rien, le problème vient de la caméra ou du réseau, pas du code. Pour configurer une caméra Hikvision, l'outil SADP du constructeur permet de la trouver sur le réseau. Le PC doit être sur le même routeur que la caméra.

## 🔒 Confidentialité

Ce dépôt ne contient **aucune donnée de l'entreprise**. L'adresse IP, les identifiants de la caméra et les enregistrements vidéo ont été retirés **pour protéger la vie privée des personnes filmées**. Pour tester, utilisez votre webcam, une vidéo ou votre propre caméra IP.

## Technologies

Python - Ultralytics YOLO (détection et suivi ByteTrack) - OpenCV - RTSP

---
*Auteur : Kadir Cassel - BUT Informatique, IUT de Villetaneuse*
