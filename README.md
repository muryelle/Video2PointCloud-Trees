# Video2PointCloud-Trees

## Description

Video2PointCloud-Trees permet de générer des nuages de points 3D géoréférencés d'arbres à partir de vidéos (ou photos) acquises avec un smartphone. Développé dans le cadre du projet **NUMeNAT** (Numériser la Nature), ce pipeline offre une chaîne de traitement complète et modulable, pouvant être étendue à la reconstruction 3D de tout type d'objet.

## Pipeline de traitement

Le pipeline intègre de manière automatisée les étapes suivantes :

1. Extraction de frames vidéo (sautable avec `--skip_extraction` si les frames existent déjà)
2. Segmentation par deep learning et création de masques (sautable avec `--skip_mask`)
3. Synchronisation frames/GPS/orientation pour géoréférencement
4. Reconstruction photogrammétrique via COLMAP
5. Géoréférencement dans le système de coordonnées spécifié (EPSG)
6. Export des nuages de points aux formats txt/laz
7. Génération d'un fichier de synthèse


## Applications mobiles

- **[SW Maps](https://play.google.com/store/apps/details?id=np.com.softwel.swmaps&hl=fr)** couplé à un GPS de précision
  - Tracé GPS , précision centimétrique

- **[Sensor Logger](https://www.tszheichoi.com/sensorlogger)**
  - Orientation (Device orientation : qz,qy,qx,qw,roll,pitch,yaw )
  - Location (GPS Coordinates  **GPS interne du smartphone** (précision métrique)
  - Fréquence d'échantillonnage : [ Hz]

## Structure du projet

```
Dossier_Projet/
├── Data/                          # Données brutes
│   ├── videos/                    # Vidéos brutes à traiter
│   ├── gps_data/                  # Données GPS externes (.csv)
│   └── gyro_data/                 # Données des capteurs internes du smartphone
│                                  # (fichiers Sensor Logger : orientation.csv, location.csv)
│
├── Output/
│   ├── pcd/                       # Nuages de points géoréférencés
│   │   ├── txt/                   # Format .txt
│   │   └── laz/                   # Format .laz
│   └── synthese_travaux.csv       # Fichier de synthèse
│
├── trees/                         # Reconstructions 3D individuelles de chaque arbre
├── processed_videos/              # Vidéos traitées
├── model_yolo/                    # Modèles YOLO pour la segmentation
└── Scripts/
    └── tree3dmodelisation.py
```

## Installation

1. Cloner le dépôt :
```bash
git clone https://github.com/muryelle/Video2PointCloud-Trees.git
cd Video2PointCloud-Trees
```

2. Installer les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python tree3dmodelisation.py \
    --project_path path/to/the/project/folder \
    --fps 2 \
    --time_offset '01:00:00.000000' \
    --tracking_file GPS.csv \
    --orientation_file orientation.csv \
    --location_file location.csv \
    --skip_extraction \
    --skip_mask \
    --yolo_model model_yolo/best.pt \
    --output_crs 2154
```

## Paramètres

| Paramètre | Description |
|-----------|-------------|
| `--project_path` | Chemin vers le dossier du projet (structure ci-dessus) |
| `--fps` | Nombre de frames vidéo à extraire par seconde (2 par défaut) |
| `--time_offset` | Décalage horaire entre l'horloge de la caméra et le GPS (format: HH:MM:SS.ffffff) |
| `--tracking_file` | Fichier GPS externe (.csv) |
| `--orientation_file` | Fichier d'orientation Sensor Logger (.csv) |
| `--location_file` | Fichier de position Sensor Logger (.csv) - GPS interne au smartphone |
| `--skip_mask` | Désactive la création de masques de segmentation |
| `--skip_extraction` | Sauter l'étape d'extraction des frames (si déjà réalisée) |
| `--output_crs` | Code EPSG du système de coordonnées projeté de sortie (défaut: 2154 - RGF93/Lambert-93 France) |

## Fonctionnement détaillé

1. **Extraction des images** en fonction du FPS défini
2. **Segmentation des arbres/objets** à l'aide de YOLO (sauf si `--skip_mask` est activé), avec possibilité d'utiliser votre propre modèle
3. **Synchronisation temporelle** frames/GPS/orientation
4. **Reconstruction 3D** avec COLMAP (utilise les masques si disponibles)
5. **Géoréférencement** du nuage de points ECEF → CRS projeté (EPSG défini)
6. **Export** des nuages de points aux formats txt/laz

## Notes
### Choix de la source GPS pour le géoréférencement

Vous pouvez utiliser la source GPS de votre choix pour le géoréférencement :
- **GPS externe (SW Maps)** → Précision centimétrique (par défaut)
- **GPS interne (Sensor Logger)** → Précision métrique 

Pour basculer entre les deux sources, modifiez la fonction ModelEcef de tree3dmodelisation.py
 :
```python
# Option 1 : GPS externe haute précision (par défaut)
f'colmap model_aligner --input_path {os.path.join(dataset_path, "dense_txt")} \
  --output_path {os.path.join(dataset_path, "ecef")} \
  --ref_images_path {gps_path} \
  --ref_is_gps 1 --alignment_type ecef --alignment_max_error 3.0'

# Option 2 : GPS interne smartphone (remplacer gps_path par sensor_smartphone_gps_file_path)
f'colmap model_aligner --input_path {os.path.join(dataset_path, "dense_txt")} \
  --output_path {os.path.join(dataset_path, "ecef")} \
  --ref_images_path {sensor_smartphone_gps_file_path} \
  --ref_is_gps 1 --alignment_type ecef --alignment_max_error 3.0'
```
- **Le script est modulaire et peut être adapté à différents outils de collecte**
- **Les formats de sortie peuvent être étendus (OBJ, PLY, etc.)**

## Auteurs

- **Murielle HOUNGAN** - murielle.houngan@gmail.com
- 

## Contribuer

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une issue ou à proposer une pull request.

## Licence



## Remerciements

Projet développé dans le cadre de **NUMeNAT** (Numériser la Nature).
