# Video2PointCloud-Trees

## Description

**Video2PointCloud-Trees** est un pipeline Python pour reconstruire des arbres en trois dimensions à partir de vidéos acquises avec un smartphone. Il combine :

- l'extraction d'images ;
- la segmentation optionnelle avec un modèle YOLO-Seg ;
- la synchronisation temporelle avec les données GNSS RTK et les capteurs du smartphone ;
- la photogrammétrie SfM/MVS avec COLMAP ;
- le géoréférencement dans un système de coordonnées métrique ;
- l'export des nuages de points au format LAZ.

Le pipeline peut être adapté à d'autres objets photogrammétriques. Pour les arbres, il permet notamment de produire un nuage géoréférencé exploitable pour l'étude du tronc, du houppier et de leur environnement.

## Protocole d'acquisition

Les vidéos sont réalisées autour des arbres selon une trajectoire circulaire. Lorsque la distance disponible permet à l'opérateur de capturer l'arbre entier dans le champ de la caméra, une seule acquisition circulaire est réalisée. Dans le cas contraire, les arbres sont scannés du haut vers le bas afin d'assurer une couverture complète du spécimen.


## Applications mobiles

- **[SW Maps](https://play.google.com/store/apps/details?id=np.com.softwel.swmaps&hl=fr)** couplé à un GPS de précision
  - Tracé GPS , précision centimétrique

- **[Sensor Logger](https://www.tszheichoi.com/sensorlogger)**
  - Orientation (Device orientation : qz,qy,qx,qw,roll,pitch,yaw )
  - Location (GPS Coordinates  **GPS interne du smartphone** (précision métrique))
  - Fréquence d'échantillonnage : [ Hz]

Les fréquences d'échantillonnage dépendent du téléphone et des options de l'application.


## Structure du dépôt

```text
Video2PointCloud-Trees/
├── data/
│   ├── videos/               # Vidéos sources
│   ├── gps_data/             # Traces GNSS RTK
│   └── gyro_data/            # Données Sensor Logger
├── docs/                     # Illustrations de documentation
├── model_yolo/               # Poids YOLO-Seg optionnels
├── output/
│   ├── pcd/laz/              # Nuages LAZ géoréférencés
│   └── *.png                 # Figures d'analyse et de visualisation
├── processed_videos/         # Vidéos traitées automatiquement
├── scripts/
│   ├── tree3dmodelisation.py # Pipeline principal
│   ├── plot_synchronisation.py
│   ├── plot_acquisition_video.py
│   └── crop_tree_by_poses.py
└── trees/                    # Répertoire de travail de chaque reconstruction
```

## Prérequis

### Outils système

- Python 3.10 ou plus récent ;
- FFmpeg et FFprobe ;
- COLMAP avec support CUDA recommandé ;
- LAStools, notamment `txt2las64`, pour l'export LAZ.

Tous les outils en ligne de commande doivent être disponibles dans le `PATH`.

### Dépendances Python

```bash
pip install numpy pandas opencv-python pillow piexif ffmpeg-python ultralytics plyfile pyproj
```

## Installation

```bash
git clone https://github.com/muryelle/Video2PointCloud-Trees.git
cd Video2PointCloud-Trees
pip install numpy pandas opencv-python pillow piexif ffmpeg-python ultralytics plyfile pyproj
```

## Reconstruction 3D

Placez les entrées dans les dossiers `data/videos`, `data/gps_data` et `data/gyro_data`, puis lancez :

```bash
python scripts/tree3dmodelisation.py \
  --project_path /chemin/vers/Video2PointCloud-Trees \
  --fps 1 \
  --time_offset 01:00:00.000000 \
  --tracking_file GPS.csv \
  --orientation_file Orientation.csv \
  --location_file Location.csv \
  --yolo_model model_yolo/best.pt \
  --output_crs 2154
```

Pour lancer la reconstruction sans segmentation YOLO :

```bash
python scripts/tree3dmodelisation.py \
  --project_path /chemin/vers/Video2PointCloud-Trees \
  --fps 1 \
  --tracking_file GPS.csv \
  --orientation_file Orientation.csv \
  --location_file Location.csv \
  --skip_mask
```

### Paramètres du pipeline principal

| Paramètre | Description | Défaut |
|---|---|---:|
| `--project_path` | Chemin racine du projet | Requis |
| `--fps` | Nombre d'images extraites par seconde | `1` |
| `--time_offset` | Décalage horaire caméra/GNSS au format `HH:MM:SS.ffffff` | `01:00:00.000000` |
| `--tracking_file` | Fichier CSV GNSS RTK | Requis |
| `--orientation_file` | Fichier CSV d'orientation Sensor Logger | Requis |
| `--location_file` | Fichier CSV du GPS interne | Requis |
| `--yolo_model` | Modèle YOLO-Seg | Requis sauf avec `--skip_mask` |
| `--skip_mask` | Désactive la segmentation | `False` |
| `--skip_extraction` | Conserve les frames déjà extraites | `False` |
| `--output_crs` | Code EPSG du CRS de sortie | `2154` |

## Visualisation et contrôle

### Synchronisation temporelle

```bash
python scripts/plot_synchronisation.py \
  --video data/videos/VIDEO.mp4 \
  --fps 1 \
  --cursor-sec 62 \
  --style rapport
```

Le script accepte aussi `--gps`, `--orientation`, `--time-offset`, `--out-png` et `--out-csv`. Pour les campagnes déjà structurées avec les conventions `Red_*` ou `Sam_*`, les fichiers peuvent être détectés automatiquement.

**Exemple avec `Sam_TP_06` :**

```bash
python scripts/plot_synchronisation.py --video data/videos/Sam_TP_06.mp4 --fps 1 --cursor-sec 62 --style rapport
```

<p align="center">
  <img src="output/Sam_TP_06_synchronisation_1fps_rapport.png" alt="Synchronisation Sam_TP_06 à 1 fps" width="850">
</p>

### Schéma d'acquisition

```bash
python scripts/plot_acquisition_video.py --video data/videos/Sam_TP_06.mp4 --fps 1
```

Ce script génère une vue de la trajectoire orbitale, des visées caméra et de frames représentatives aux quatre quadrants.

<p align="center">
  <img src="output/Sam_TP_06_schema_acquisition_rapport.png" alt="Schéma d'acquisition Sam_TP_06" width="850">
</p>

### Isolation de l'arbre

Après une reconstruction COLMAP géoréférencée :

```bash
python scripts/crop_tree_by_poses.py --dataset trees/Sam_TP_06
```

Le script utilise les poses caméras pour estimer le centre de l'arbre, filtrer l'environnement et exporter un nouveau fichier LAZ : output/pcd/laz/VIDEO_<EPSG>_isolated.laz

<p align="center">
  <img src="output/Sam_TP_06_isolation_poses_rapport.png" alt="Isolation de l'arbre Sam_TP_06" width="850">
</p>

<p align="center">
  <table>
    <tr>
      <td align="center">
        <img src="docs/nuage_de_points.gif" alt="Nuage de points" width="600">
      </td>
      <td align="center">
        <img src="docs/nuage_de_points_2.gif" alt="Nuage de points 2" width="600">
      </td>
    </tr>
  </table>
</p>




### Estimation des variables dendrométriques
```bash
python scripts/analyze_tree_metrics.py --laz output/pcd/laz/Sam_TP_06.laz
```
<p align="center">
  <table>
    <tr>
      <td align="center">
        <img src="output/Sam_TP_06_tree_metrics.png" alt="Cinq graphes dendrométriques Sam_TP_06" width="1500">
      </td>
    </tr>
  </table>
</p>

Pour des estimations plus approfondies et des paramètres morphologiques détaillés de l'arbre, utiliser [AdQSM](https://github.com/GuangpengFan/AdQSM) ou [RaycloudTools](https://github.com/csiro-robotics/raycloudtools) et [treetools](https://github.com/csiro-robotics/treetools).

<p align="center">
  <table>
    <tr>
      <td align="center">
        <img src="docs/adqsm.gif" alt="Démonstration AdQSM" width="600">
      </td>
      <td align="center">
        <img src="docs/adqsm.gif" alt="Démonstration AdQSM" width="600">
      </td>
    </tr>
  </table>
</p>




## Formats d'entrée

### Vidéo

- MP4, MOV ou autre format lisible par FFmpeg ;
- métadonnée `creation_time` recommandée ;
- durée accessible par FFprobe ;
- mode portrait recommandé pour les acquisitions actuelles.

### Trace GNSS RTK

Format CSV attendu :

- `Time` ;
- `Lat` ;
- `Lon` ;
- `Ortho Height` ;
- informations optionnelles de qualité RTK, précision horizontale et hauteur d'instrument.

### Orientation Sensor Logger

Format CSV attendu :

- `time` en nanosecondes ;
- `qx`, `qy`, `qz`, `qw` ;
- `roll`, `pitch`, `yaw` en radians.

## Sorties

Pour chaque vidéo traitée :

```text
trees/<video>/
├── gps.txt
├── rotation.txt
├── location.txt
├── images/
├── sparse/
├── dense/
├── dense_txt/
├── ecef/
└── ecef_txt/
```

Les sorties principales sont :

- `dense/fused.ply` : nuage dense RGB ;
- `ecef_txt/points3D.txt` : nuage aligné en ECEF ;
- `output/pcd/laz/<video>_<EPSG>.laz` : nuage géoréférencé RGB ;
- `output/pcd/laz/<video>_<EPSG>_isolated.laz` : nuage filtré ;
- les figures de synchronisation et d'acquisition générées dans `output/`.

## Source GPS pour l'alignement

Deux sources peuvent être utilisées :

- **GPS externe RTK** : précision centimétrique ;
- **GPS interne du smartphone** : précision métrique.

Dans `ModelEcef`, la source peut être remplacée en transmettant le fichier synchronisé correspondant au paramètre `--ref_images_path`. Il est recommandé d'évaluer la qualité de l'alignement avec plusieurs données indépendantes avant d'interpréter les coordonnées finales.



## Auteur

**Murielle HOUNGAN**

Développé dans le cadre du projet **NUMeNAT** (Numériser la Nature).

## Contribuer

Les contributions sont les bienvenues : corrections, nouvelles options, améliorations de synchronisation, compatibilité de formats, tests et documentation.

## Licence

Ajouter ici la licence du dépôt lorsqu'elle aura été choisie.
