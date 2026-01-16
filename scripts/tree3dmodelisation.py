#!/usr/bin/env python3
"""
Script de reconstruction 3D d'arbres ou tout autre objet à partir de vidéos smartphone
Usage: python tree3d.py --project_path /path/to/project [options]
"""

import os
import sys
import argparse
import subprocess
import shutil
import glob
import re
from pathlib import Path
from timeit import default_timer as timer
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import cv2 as cv
import PIL.Image
from PIL import Image
import piexif
import ffmpeg
from ultralytics import YOLO
from plyfile import PlyData
from pyproj import Transformer

import ultralytics
from ultralytics import YOLO

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='From video to 3D tree reconstruction.',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    parser.add_argument('--project_path',type=str,required=True,help='path to the project folder')
    parser.add_argument('--fps',type=int, default=4,help='Number of frames per second to extract')
    parser.add_argument('--time_offset',type=str, default='01:00:00.000000',help='GMT time difference between the camera and the GPS (format: HH:MM:SS.ffffff)')
    parser.add_argument('--tracking_file',type=str,required=True,help='GPS file (required)')
    parser.add_argument('--orientation_file',type=str,required=True,help='Orientation file (required)')
    parser.add_argument('--location_file',type=str,required=True,help='location file (required)')
    parser.add_argument('--skip_extraction',action='store_true',help='Skip frame extraction if already done')
    parser.add_argument('--skip_mask',action='store_true',help='Skip mask creation')
    parser.add_argument('--yolo_model', type=str, required='--skip_mask' not in sys.argv, help='model yolo pour segmentation (required if --skip_mask is not used)')
    parser.add_argument('--output_crs',type=int,default=2154,help='EPSG code of the output coordinate system')
    return parser.parse_args()


def StructureDossier(videos_path, project_path, args):
    video_extensions = ['.mp4', '.mov', '.avi', '.mkv', '.flv', '.wmv']
    list_videos = [
        e for e in os.listdir(videos_path) 
        if os.path.splitext(e)[1].lower() in video_extensions
    ]
    dic = {}
    
    for video_file in list_videos:
        folder_name = os.path.splitext(video_file)[0]
        dic[folder_name] = []

        video_path = os.path.join(project_path, 'data','videos', video_file)
        processed_videos_path = os.path.join(project_path,'processed_videos')
        images_path = os.path.join(project_path, 'trees', folder_name, 'images')
        mask_path = os.path.join(project_path, 'trees', folder_name, 'mask')
        dataset_path = os.path.join(project_path, 'trees', folder_name)
        
        os.makedirs(images_path, exist_ok=True)
        os.makedirs(mask_path, exist_ok=True)
        os.chdir(dataset_path)

        # create subfolder
        subfolders = ['sparse', 'dense', 'sparse_txt', 'dense_txt', 'ecef', 'ecef_txt']
        for folder in subfolders:
            os.makedirs(os.path.join(dataset_path, folder), exist_ok=True)

        # Fichiers de configuration
        # ondulation_path = os.path.join(project_path, 'ondulation_geoide.csv')
        trackings_path = os.path.join(project_path, 'data','gps_data', args.tracking_file)
        smartphone_rot_file_path = os.path.join(project_path, 'data', 'gyro_data', args.orientation_file)
        smartphone_gps_file_path = os.path.join(project_path, 'data', 'gyro_data', args.location_file)
        
        gps_path = os.path.join(dataset_path, 'gps.txt')
        sensor_smartphone_rot_file_path = os.path.join(dataset_path, 'rotation.txt')
        sensor_smartphone_gps_file_path = os.path.join(dataset_path, 'location.txt')
        gps_quaternion_file_path = os.path.join(dataset_path, 'gps&rotation.txt')
        
        pcd_ecef = os.path.join(dataset_path, 'ecef_txt', 'points3D.txt')
        pcd_wgs = os.path.join(project_path, 'output', 'pcd','Txt', '')
        
        #my_model_path = os.path.join(project_path, 'model_yolo_seg', 'best.pt')
        my_model_path = args.yolo_model
        #fps= args.fps
        
        time_start_processing = timer()
        
        dic[folder_name].extend([
            project_path, folder_name, video_path, images_path, dataset_path, mask_path,
            trackings_path, smartphone_rot_file_path, gps_path,sensor_smartphone_rot_file_path, smartphone_gps_file_path, sensor_smartphone_gps_file_path, gps_quaternion_file_path,
            pcd_ecef, pcd_wgs, my_model_path, processed_videos_path,
            time_start_processing
        ])
    
    return dic


def ExtractionFrames(video_path, images_path, fps):
    """Extract frames from the video"""
    extract_start_time = timer()
    command = f'ffmpeg -i {video_path} -qscale:v 1 -qmin 1 -vf fps={fps} {images_path}/image-%1d.png'
    print(f"\n{datetime.now()} :: Running frame extraction: {command}")
    subprocess.call(command, shell=True)
    extraction_time = timer() - extract_start_time
    return extraction_time


def CreateMask(my_model_path, images_path, mask_path):
    """Create segmentation masks with YOLO"""
    maskcreate_start_time = timer()
    
    print(f"\n{datetime.now()} :: Running image segmentation")
    my_model = YOLO(my_model_path)
    results = my_model.predict(source=images_path, conf=0.25, save=True)
    
    print(f"\n{datetime.now()} :: Running mask creation")
    Path(mask_path).mkdir(parents=True, exist_ok=True)
    
    for r in results:
        img = np.copy(r.orig_img)
        img_name = Path(r.path).stem
        b_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        max_area = 0
        largest_contour = None
        
        for ci, c in enumerate(r):
            label = c.names[c.boxes.cls.tolist().pop()]
            contour = c.masks.xy.pop()
            contour = contour.astype(np.int32)
            contour = contour.reshape(-1, 1, 2)
            area = cv.contourArea(contour)
            
            if area > max_area:
                max_area = area
                largest_contour = contour
        
        if largest_contour is not None:
            cv.drawContours(b_mask, [largest_contour], -1, (255), thickness=cv.FILLED)
        
        mask_filename = Path(mask_path) / f"mask_{img_name}.png.png"
        cv.imwrite(str(mask_filename), b_mask)
    
    maskcreate_time = timer() - maskcreate_start_time
    return maskcreate_time


def HeureDebFinVideo(video_path, time_offset):
    """Extract the start and end times of the video"""
    try:
        print(f"\n{datetime.now()} :: Running HeureDebFinVideo")
        info = ffmpeg.probe(video_path)
    except ffmpeg.Error as e:
        print(f"Error while playing the video: {e.stderr}")
        return None, None, None
    
    creation_time = info['format']['tags'].get('creation_time')
    if not creation_time:
        print(f"No creation information found in the metadata.")
        return None, None, None
    
    duration = float(info['format']['duration'])
    
    try:
        end_video = datetime.strptime(creation_time, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError as e:
        print(f"Error while converting hour: {e}")
        return None, None, None
    
    duration_timedelta = timedelta(seconds=duration)
    start_video = end_video - duration_timedelta
    
    start_video = pd.to_datetime(start_video)
    end_video = pd.to_datetime(end_video)
    
    video_start_time = start_video.time()
    video_end_time = end_video.time()
    
    try:
        ecart_gmt = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    except ValueError as e:
        print(f"Error converting time difference: {e}")
        return None, None, None
    
    ecart_timedelta = timedelta(hours=ecart_gmt.hour, minutes=ecart_gmt.minute, seconds=ecart_gmt.second)
    corrected_video_start_time = datetime.combine(datetime.min, video_start_time) + ecart_timedelta
    corrected_video_end_time = datetime.combine(datetime.min, video_end_time) + ecart_timedelta
    
    return end_video.date(), corrected_video_start_time.time(), corrected_video_end_time.time()


def TraceGPS(trackings_path, folder_name,gps_path, 
                   corrected_video_start_time, corrected_video_end_time, 
                   end_video, fps):
    """"Analyze GPS file and synchronize with frames"""
    analyseGPS_start_time = timer()
    print(f"\n{datetime.now()} :: Running TraceGPS")
    # Load GPS data
    waypoints = pd.read_csv(trackings_path, sep=',', decimal=".")
    
    # Clean time
    waypoints['time_clean'] = waypoints['Time'].str.replace(r' GMT[+-]\d{2}:\d{2}', '', regex=True)
    waypoints['time_dt'] = pd.to_datetime(waypoints['time_clean'])
    waypoints['time_only'] = waypoints['time_dt'].dt.time
    waypoints['date_only'] = waypoints['time_dt'].dt.date
    
    # Filter for video timeframe (Temporal filtering)
    mask = (
        (waypoints['time_only'] >= corrected_video_start_time) &
        (waypoints['time_only'] <= corrected_video_end_time) &
        (waypoints['date_only'] == end_video)
    )
    gps_video = waypoints[mask].copy().sort_values('time_dt')
    
    if len(gps_video) == 0:
        raise ValueError("Aucun point GPS dans l'intervalle vidéo")
    
    # Calculate relative time in seconds
    gps_video['rel_time'] = (gps_video['time_dt'] - gps_video['time_dt'].iloc[0]).dt.total_seconds()
    total_duration = gps_video['rel_time'].iloc[-1]
    
    # Generate frame times
    frame_interval = 1.0 / fps
    num_frames = int(total_duration * fps)
    frame_times = np.linspace(0, total_duration, num_frames, endpoint=False)
    
    # Interpolate coordinates
    gps_times = gps_video['rel_time'].values
    
    def safe_interp(target_times, source_times, source_values):
        """Safe interpolation with bounds checking"""
        return np.interp(target_times, source_times, source_values, 
                        left=source_values[0], right=source_values[-1])
    
    lat_interp = safe_interp(frame_times, gps_times, gps_video['Lat'].values)
    lon_interp = safe_interp(frame_times, gps_times, gps_video['Lon'].values)
    alt_interp = safe_interp(frame_times, gps_times, gps_video['Ortho Height'].values)
    
    # Create output
    frames_data = []
    for i in range(num_frames):
        frames_data.append({
            'Images': f'image-{i+1:01d}.png',
            'Lat': lat_interp[i],
            'Lon': lon_interp[i],
            'Alt': alt_interp[i],
            'Frame': i+1,
            'Time_sec': frame_times[i],
            'Time_sec_gps': gps_times[i]
        })
    
    result = pd.DataFrame(frames_data)
    images_coords = result[["Images", "Lat", "Lon", "Alt"]]
    images_coords.to_csv(gps_path, sep='\t', index=False, header=True)
    analyseGPS_time = timer() - analyseGPS_start_time
    return images_coords, analyseGPS_time


def QuaternionEulerAngle(smartphone_rot_file_path, folder_name, sensor_smartphone_rot_file_path,
                         corrected_video_start_time, corrected_video_end_time, end_video, time_offset,fps):
    """Retrieve orientation data from smartphone sensors -sensorlogger"""
    quaternion_start_time = timer()
    print(f"\n{datetime.now()} :: Running QuaternionEulerAngle")

    orientation_data = pd.read_csv(smartphone_rot_file_path, sep=',', decimal=".")
    orientation_data['time'] = pd.to_datetime(orientation_data['time'] / 1e9, unit='s')

    Ecart_GMT = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    ecartGMT = timedelta(hours=Ecart_GMT.hour, minutes=Ecart_GMT.minute, seconds=Ecart_GMT.second)
    orientation_data['time_corrige'] = orientation_data['time'] + ecartGMT
    orientation_data["time_acq"] = orientation_data["time_corrige"].dt.time
    orientation_data["date"] = orientation_data["time"].dt.date

    mask_orientation=(
        (orientation_data["time_acq"] >= corrected_video_start_time) & 
        (orientation_data["time_acq"] <= corrected_video_end_time) & 
        (orientation_data['date'] == end_video)
    )
    orientation_video = orientation_data[mask_orientation].copy().sort_values('time_corrige')

    if len(orientation_video) == 0:
        raise ValueError("Aucun point GPS dans l'intervalle vidéo")

    # Calculate relative time in seconds
    orientation_video['rel_time'] = (orientation_video['time_corrige'] - orientation_video['time_corrige'].iloc[0]).dt.total_seconds()
    total_duration = orientation_video['rel_time'].iloc[-1]


    # Generate frame times
    frame_interval = 1.0 / fps
    num_frames = int(total_duration * fps)
    frame_times = np.linspace(0, total_duration, num_frames, endpoint=False)

    # Interpolate coordinates
    orientation_times = orientation_video['rel_time'].values

    def safe_interp(target_times, source_times, source_values):
            """Safe interpolation with bounds checking"""
            return np.interp(target_times, source_times, source_values, 
                            left=source_values[0], right=source_values[-1])
        
    qz_interp = safe_interp(frame_times, orientation_times, orientation_video['qz'].values)
    qy_interp = safe_interp(frame_times,orientation_times, orientation_video['qy'].values)
    qx_interp = safe_interp(frame_times, orientation_times, orientation_video['qx'].values)
    qw_interp = safe_interp(frame_times, orientation_times, orientation_video['qw'].values)
    roll_interp = safe_interp(frame_times,orientation_times, orientation_video['roll'].values)
    pitch_interp = safe_interp(frame_times, orientation_times, orientation_video['pitch'].values)
    yaw_interp = safe_interp(frame_times, orientation_times, orientation_video['yaw'].values)
        
    # Create output
    frames_data = []
    for i in range(num_frames):
        frames_data.append({
            'Images': f'image-{i+1:01d}.png',
            'qz': qz_interp[i],
            'qy': qy_interp[i],
            'qx': qx_interp[i],
            'qw': qw_interp[i],
            'roll': roll_interp[i],
            'pitch': pitch_interp[i],
            'yaw': yaw_interp[i],
            'Frame': i+1,
            'Time_sec': frame_times[i],
            'Time_sec_gps': orientation_times[i]
        })

        result = pd.DataFrame(frames_data)
        images_orientation = result[["Images", "qz", "qy", "qx", "qw", "roll", "pitch","yaw"]]
        images_orientation.to_csv(sensor_smartphone_rot_file_path, sep='\t', index=True, header=True)
        
    
    quaternion_time = timer() - quaternion_start_time
    return orientation_video, quaternion_time


def gpsSmartphone(smartphone_gps_file_path, folder_name, sensor_smartphone_gps_file_path,
                         corrected_video_start_time, corrected_video_end_time, end_video, time_offset,fps):

    location_start_time = timer()
    print(f"\n{datetime.now()} :: Running SmartphoneLocation")

    location_data = pd.read_csv(smartphone_gps_file_path, sep=',', decimal=".")
    location_data['time'] = pd.to_datetime(location_data['time'] / 1e9, unit='s')


    Ecart_GMT = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    ecartGMT = timedelta(hours=Ecart_GMT.hour, minutes=Ecart_GMT.minute, seconds=Ecart_GMT.second)
    location_data['time_corrige'] = location_data['time'] + ecartGMT
    location_data["time_acq"] = location_data["time_corrige"].dt.time
    location_data["date"] = location_data["time"].dt.date

    mask_location=(
        (location_data["time_acq"] >= corrected_video_start_time) & 
        (location_data["time_acq"] <= corrected_video_end_time) & 
        (location_data['date'] == end_video)
    )
    location_video = location_data[mask_location].copy().sort_values('time_corrige')

    if len(location_video) == 0:
        raise ValueError("Aucun point GPS dans l'intervalle vidéo")

    # Calculate relative time in seconds
    location_video['rel_time'] = (location_video['time_corrige'] - location_video['time_corrige'].iloc[0]).dt.total_seconds()
    total_duration = location_video['rel_time'].iloc[-1]

    # Generate frame times
    frame_interval = 1.0 / fps
    num_frames = int(total_duration * fps)
    frame_times = np.linspace(0, total_duration, num_frames, endpoint=False)

    # Interpolate coordinates
    location_times = location_video['rel_time'].values# Generate frame times
    frame_interval = 1.0 / fps
    num_frames = int(total_duration * fps)
    frame_times = np.linspace(0, total_duration, num_frames, endpoint=False)

    # Interpolate coordinates
    location_times = location_video['rel_time'].values

    def safe_interp(target_times, source_times, source_values):
            """Safe interpolation with bounds checking"""
            return np.interp(target_times, source_times, source_values, 
                            left=source_values[0], right=source_values[-1])
        
    altitude_interp = safe_interp(frame_times, location_times, location_video['altitude'].values)
    longitude_interp = safe_interp(frame_times,location_times, location_video['longitude'].values)
    latitude_interp = safe_interp(frame_times, location_times, location_video['latitude'].values)
        
    # Create output
    frames_data = []
    for i in range(num_frames):
        frames_data.append({
            'Images': f'image-{i+1:01d}.png',
            'altitude': altitude_interp[i],
            'longitude': longitude_interp[i],
            'latitude': latitude_interp[i],
            'Frame': i+1,
            'Time_sec': frame_times[i],
            'Time_sec_gps': location_times[i]
        })

        result = pd.DataFrame(frames_data)
        images_location = result[["Images", "latitude", "longitude", "altitude"]]
        images_location.to_csv(sensor_smartphone_gps_file_path, sep='\t', index=True, header=True)
            
        
    location_time = timer() - location_start_time

    return location_video, location_time


def DegToDms(deg):
    """Convert decimal degrees to degrees, minutes, seconds format"""
    d = int(deg)
    m = int((deg - d) * 60)
    s = (deg - d - m / 60) * 3600
    return (d, m, s)


def Prepare_gps_data(lat, lon, alt):
    """Prepare GPS data in EXIF format"""
    # Convert to absolute values for degree/minute/second conversion
    lat_deg, lon_deg = DegToDms(abs(lat)), DegToDms(abs(lon))
    
    # Create the GPS IFD dictionary
    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: 'N' if lat >= 0 else 'S',
        piexif.GPSIFD.GPSLatitude: ((lat_deg[0], 1), (lat_deg[1], 1), (int(lat_deg[2] * 100), 100)),
        piexif.GPSIFD.GPSLongitudeRef: 'E' if lon >= 0 else 'W',
        piexif.GPSIFD.GPSLongitude: ((lon_deg[0], 1), (lon_deg[1], 1), (int(lon_deg[2] * 100), 100)),
        piexif.GPSIFD.GPSAltitude: (int(alt * 100), 100),
        piexif.GPSIFD.GPSAltitudeRef: 0 if alt >= 0 else 1,
    }
    return gps_ifd


def AddCoordsToFrames(images_path, gps_path):
    """Add GPS coordinates to image EXIF data for multiple frames"""
    createexif_start_time = timer()
    
    # Initialize counter for processed images
    processed_count = 0
    
    try:
        print(f"\n{datetime.now()} :: Running AddCoordsToFrames")
        with open(gps_path, "r") as file:
            lines = file.readlines()[1:]  # Skip header line
    except FileNotFoundError:
        print(f"\nGPS file not found: {gps_path}")
        return 0
    
    for line in lines:
        try:
            # Split each line by whitespace
            col = re.split(r'\s+', line.strip())
            image_name = os.path.join(images_path, col[0])
            lat = float(col[1])
            lon = float(col[2])
            alt = float(col[3])
            
            # Construct full path to the image
            image_path = os.path.join(images_path, image_name)
            
            if not os.path.exists(image_path):
                print(f"Image {image_path} not found.")
                continue
            
            # Open image and prepare GPS data
            img = PIL.open(image_path)
            gps_ifd = Prepare_gps_data(lat, lon, alt)
            
            # Load existing EXIF data if present
            exif_data = img.info.get("exif", None)
            exif_dict = piexif.load(exif_data) if exif_data else {
                "0th": {}, "Exif": {}, "GPS": {}, "Interop": {}, "1st": {}, "thumbnail": None
            }
            
            # Add GPS data to the dictionary
            exif_dict["GPS"] = gps_ifd
            
            # Convert back to bytes and save with new EXIF
            exif_bytes = piexif.dump(exif_dict)
            img.save(image_path, "jpeg", exif=exif_bytes)
            
            processed_count += 1
            print(f"Processed: {image_name}")
        
        except Exception as e:
            print(f"Error while processing {line.strip()}: {e}")
    
    createexif_time = timer() - createexif_start_time
    print(f"Finished adding GPS coordinates. Processed {processed_count} images in {createexif_time:.2f} seconds.")
    return createexif_time


def ColmapSparse(dataset_path):
    """Perform sparse reconstruction using COLMAP"""
    colmapSparse_start_time = timer()
    
    cmd_sparse = [
        f'colmap database_creator --database_path {dataset_path}/database.db',
        f'colmap feature_extractor --database_path {dataset_path}/database.db --image_path {dataset_path}/images --ImageReader.camera_model PINHOLE --SiftExtraction.estimate_affine_shape=true --SiftExtraction.domain_size_pooling=true',
        f'colmap sequential_matcher --SiftMatching.guided_matching=true --database_path {dataset_path}/database.db',
        f'colmap mapper --database_path {dataset_path}/database.db --image_path {dataset_path}/images --output_path {dataset_path}/sparse'
    ]
    
    for cmd in cmd_sparse:
        try:
            print(f"\n{datetime.now()} :: Running command: {cmd}")
            subprocess.run(cmd, shell=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Command failed: {cmd}\nReturn code: {e.returncode}")
            break
    
    colmapSparse_time = timer() - colmapSparse_start_time
    return colmapSparse_time


def ColmapSparseWithMask(dataset_path):
    """Perform sparse reconstruction using COLMAP"""
    ColmapSparseWithMask_start_time = timer()
    
    cmd_SparseWithMask = [
        f'colmap database_creator --database_path {dataset_path}/database.db',
        f'colmap feature_extractor --database_path {dataset_path}/database.db --image_path {dataset_path}/images --ImageReader.mask_path {dataset_path}/mask --ImageReader.camera_model PINHOLE --SiftExtraction.estimate_affine_shape=true --SiftExtraction.domain_size_pooling=true',
        f'colmap sequential_matcher --SiftMatching.guided_matching=true --database_path {dataset_path}/database.db',
        f'colmap mapper --database_path {dataset_path}/database.db --image_path {dataset_path}/images --output_path {dataset_path}/sparse'
    ]
    
    for cmd in cmd_SparseWithMask:
        try:
            print(f"\n{datetime.now()} :: Running command: {cmd}")
            subprocess.run(cmd, shell=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Command failed: {cmd}\nReturn code: {e.returncode}")
            break
    
    colmapSparse_time  = timer() - ColmapSparseWithMask_start_time
    return  colmapSparse_time 


def ColmapDense(dataset_path):
    """Perform dense reconstruction using COLMAP"""
    colmapDense_start_time = timer()
    sparse_path = os.path.join(dataset_path, "sparse")
    
    # Find the largest sparse folder (containing the most points)
    max_size = 0
    max_folder = None
    
    for folder in os.listdir(sparse_path):
        folder_path = os.path.join(sparse_path, folder)
        points3d_path = os.path.join(folder_path, "points3D.bin")
        
        if os.path.isfile(points3d_path):
            points3d_size = os.path.getsize(points3d_path)
            print(f"\n{folder}: {points3d_size} bytes")
            
            if points3d_size > max_size:
                max_size = points3d_size
                max_folder = folder
    
    sparse_model_path = os.path.join(sparse_path, max_folder)
    
    
    cmd_dense = [
        f'colmap bundle_adjuster --input_path {sparse_model_path} --output_path {sparse_model_path} --BundleAdjustment.refine_principal_point 1',
        f'colmap model_converter --input_path {sparse_model_path} --output_path {os.path.join(dataset_path, "sparse_txt")} --output_type TXT',
        f'colmap image_undistorter --image_path {os.path.join(dataset_path, "images")} --input_path {sparse_model_path} --output_path {os.path.join(dataset_path, "dense")} --output_type COLMAP --max_image_size 9000',
        f'colmap patch_match_stereo --workspace_path {os.path.join(dataset_path, "dense")} --workspace_format COLMAP --PatchMatchStereo.gpu_index 0 --PatchMatchStereo.max_image_size 1000 --PatchMatchStereo.cache_size 64 --PatchMatchStereo.num_samples 10',
        f'colmap stereo_fusion --workspace_path {os.path.join(dataset_path, "dense")} --workspace_format COLMAP --input_type geometric --output_path {os.path.join(dataset_path, "dense", "fused.ply")}'
    ]
    
    for cmd in cmd_dense:
        try:
            print(f"\n{datetime.now()} :: Running command: {cmd}")
            subprocess.run(cmd, shell=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Command failed: {cmd}\nReturn code: {e.returncode}")
            break
    
    colmapDense_time = timer() - colmapDense_start_time
    return colmapDense_time


def ColmapFusedConvert(dataset_path):
    """Convert the fused PLY file to a text format COLMAP-compatible file"""
    georef_start_time = timer()
    print(f"\n{datetime.now()} :: Running georeferencement")
    
    fused_path = os.path.join(dataset_path, "dense", "fused.ply")
    output_path = os.path.join(dataset_path, "dense_txt", 'points3D.txt')
    
    # Check if fused PLY exists
    if not os.path.exists(fused_path):
        print(f"Error: Fused PLY file not found at {fused_path}")
        return
    
    try:
        plydata = PlyData.read(fused_path)
    except Exception as e:
        print(f"Error reading PLY file {fused_path}: {e}")
        return
    
    vertex_data = plydata.elements[0].data
    num_points = len(vertex_data)
    
    fused_data = []
    header = f"""# 3D point list with one line of data per point:
#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)
# Number of points: {num_points}, mean track length: 0"""
    
    fused_data.append(header)
    
    for i, point in enumerate(vertex_data):
        POINT3D_ID = i + 1
        X, Y, Z = point['x'], point['y'], point['z']
        R, G, B = point['red'], point['green'], point['blue']
        fused_data.append(f"{POINT3D_ID} {X} {Y} {Z} {R} {G} {B} -1")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    try:
        with open(output_path, 'w') as f:
            for line in fused_data:
                f.write(line + '\n')
        print(f"\nConverted fused file to: {output_path}")
    except Exception as e:
        print(f"Error writing to {output_path}: {e}")


def CopyFiles(dataset_path):
    """Copies camera.txt and images.txt from sparse_txt to dense_txt"""
    try:
        file_cameras_txt = os.path.join(dataset_path, "sparse_txt", 'cameras.txt')
        file_images_txt = os.path.join(dataset_path, "sparse_txt", 'images.txt')
        destination_folder = os.path.join(dataset_path, "dense_txt")
        
        shutil.copy(file_cameras_txt, destination_folder)
        shutil.copy(file_images_txt, destination_folder)
    except FileNotFoundError as e:
        print(f"\nFile not found: {e.filename}")
    except Exception as e:
        print(f"\nAn error occurred: {e}")


def ModelEcef(dataset_path, gps_path):
    """Generates ECEF model and converts to txt format"""

    # ... COLMAP commands for alignment and conversion ...
    cmds_ecef = [
        f'colmap model_aligner --input_path {os.path.join(dataset_path, "dense_txt")} --output_path {os.path.join(dataset_path, "ecef")} --ref_images_path {gps_path} --ref_is_gps 1 --alignment_type ecef --alignment_max_error 3.0',
        f'colmap model_converter --input_path {os.path.join(dataset_path, "ecef")} --output_path {os.path.join(dataset_path, "ecef_txt")} --output_type TXT'
    ]
    
    for command in cmds_ecef:
        try:
            print(f"\n{datetime.now()} :: Running command: {command}")
            subprocess.run(command, shell=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Command failed: {command}\nReturn code: {e.returncode}")


def ConvertEcefToWgs(dataset_path, pcd_wgs, folder_name, output_crs):
    """Converts ECEF model to WGS coordinate system"""
    pcd_ecef_file = os.path.join(dataset_path, "ecef_txt", 'points3D.txt')
    output_file = os.path.join(pcd_wgs, f"{folder_name}_{output_crs}.txt")
    
    # ... code for conversion using a transformer library ...
    try:
        print(f"\n{datetime.now()} :: Running ConvertEcefToWgs")
        transformer = Transformer.from_crs(4978, output_crs)
        
        with open(pcd_ecef_file, 'r') as f_in, open(output_file, 'w') as f_out:
            for _ in range(3):
                next(f_in)
            
            for line in f_in:
                fields = line.split(' ')
                point_id = fields[0]
                r, g, b = map(int, fields[4:7])
                x, y, z = map(float, fields[1:4])
                wgs_x, wgs_y, wgs_z = transformer.transform(x, y, z)
                f_out.write(f'{wgs_x} {wgs_y} {wgs_z} {r} {g} {b}\n')
        
        print(f"Output file generated at: {output_file}")
    except FileNotFoundError as e:
        print(f"File not found: {e.filename}")


def MoveToProcessedVideos(video_path,processed_videos_path):
    """Move the processed video to the processed videos folder"""
    try:
        print(f"\n {datetime.now()} :: Running MoveToProcessedVideos")
        video_name = os.path.basename(video_path)
        destination = os.path.join(processed_videos_path, video_name)
        shutil.move(video_path, destination)
        print(f"Video moved to {destination}")
    except Exception as e:
        print(f"Error while moving the video: {e}")


def CountFrames(dataset_path):
    """Count the total number of images extracted"""
    image_extensions = ['*.jpg', '*.png']
    count_img = 0
    for extension in image_extensions:
        count_img += len(glob.glob(os.path.join(dataset_path, "images", extension)))
    return count_img


def CountFramesUsed(dataset_path):
    """Count the number of images used for reconstruction"""
    image_extensions = ['*.jpg', '*.png']
    count_img_used = 0
    for extension in image_extensions:
        count_img_used += len(glob.glob(os.path.join(dataset_path, "dense", 'images', extension)))
    return count_img_used


def GenerateSynthesis(dataset_path, project_path, time_start_processing, folder_name,
                     extraction_time, maskcreate_time, analyseGPS_time, quaternion_time,location_time,
                     createexif_time, colmapSparse_time, colmapDense_time):
    """Generate a synthesis of the work and save it to a CSV file"""
    print(f"\n {datetime.now()} :: Running GenerateSynthesis")
    
    synthese = []
    time_end_processing = timer()
    nbre_frame = CountFrames(dataset_path)
    nbre_frame_used = CountFramesUsed(dataset_path)
    duration_processing = time_end_processing - time_start_processing
    
    synthese.append((
        folder_name, nbre_frame, nbre_frame_used, colmapSparse_time,
        colmapDense_time, duration_processing
    ))
    
    synthese_df = pd.DataFrame(synthese, columns=[
        "Tree", "Frames Extracted", "Frames Used", "Sparse Time", "Dense Time", "Total Time"

    ])
    
    output_csv_path = os.path.join(project_path, 'synthese_travaux.csv')
    
    if os.path.exists(output_csv_path):
        old_df = pd.read_csv(output_csv_path, sep=';')
        synthese_df = pd.concat([old_df, synthese_df], ignore_index=True)
    
    synthese_df.to_csv(output_csv_path, sep=';', index=False, header=True)
    print(f"Synthesis updated and saved in {output_csv_path}")
    return synthese_df


def main():
    """Main function"""
    args = parse_arguments()
    
    print("="*80)
    print(f"Starting Main Processing - {datetime.now()}")
    print("="*80)
    print(f"Dossier Projet: {args.project_path}")
    print(f"valeur FPS: {args.fps}")
    print(f"time Offset: {args.time_offset}")
    print(f"CRS de sortie: {args.output_crs}")
    print("="*80)
    
    # check path
    videos_path = os.path.join(args.project_path,'data', 'videos')
    if not os.path.exists(videos_path):
        print(f"\nError: Directory doesn't exist : {videos_path}")
        sys.exit(1)
    
    # Create necessary directories
    os.makedirs(os.path.join(args.project_path, 'output','pcd', 'Txt'), exist_ok=True)
    os.makedirs(os.path.join(args.project_path, 'processed_videos'), exist_ok=True)
    
    # Folder structure
    dic = StructureDossier(videos_path, args.project_path, args)
    
    if not dic:
        print("No video file found in directory videos/")
        sys.exit(0)
    
    # Processing each video file
    for folder_name, paths in dic.items():
        print("\n" + "="*80)
        print(f"Processing video: {folder_name}")
        print("="*80 + "\n")
        
        # Unpacking path
        (project_path, folder_name, video_path, images_path, dataset_path, mask_path,
            trackings_path, smartphone_rot_file_path, gps_path,
            sensor_smartphone_rot_file_path, smartphone_gps_file_path, sensor_smartphone_gps_file_path, gps_quaternion_file_path,
            pcd_ecef, pcd_wgs, my_model_path, processed_videos_path,
            time_start_processing) = paths
        
        # Frames extraction 
        if not args.skip_extraction:
            extraction_time = ExtractionFrames(video_path, images_path, args.fps)
            print(f"\n Extraction frames: {extraction_time:.2f}s")
        else:
            extraction_time = 0
            print("Extraction frames: skipped")
        
        # Creating mask
        if not args.skip_mask and os.path.exists(my_model_path):
            print(my_model_path)
            maskcreate_time = CreateMask(my_model_path, images_path, mask_path)
            print(f"\n Creation masks: {maskcreate_time:.2f}s")
        else:
            maskcreate_time = 0
            print("Creation masks: skipped")
        
        # Video time analysis
        end_video, corrected_video_start_time, corrected_video_end_time = HeureDebFinVideo(
            video_path, args.time_offset
        )
        
        if not end_video:
            print(f"ERROR: Failed to extract hour from video : {folder_name}")
            continue
        
        print(f"\n Video period: {corrected_video_start_time} -> {corrected_video_end_time}")
        
        # GPS Processing
        try:
            images_coords, analyseGPS_time = TraceGPS(
                trackings_path, folder_name, gps_path,
                corrected_video_start_time, corrected_video_end_time, end_video, args.fps
            )
            print(f"\n Analyse GPS: {analyseGPS_time:.2f}s ({len(images_coords)} points)")
        except Exception as e:
            print(f"ERROR GPS: {e}")
            continue
        
        # Orientation Processing
        try:
            orientation_video, quaternion_time = QuaternionEulerAngle(
                smartphone_rot_file_path, folder_name, sensor_smartphone_rot_file_path,
                corrected_video_start_time, corrected_video_end_time, end_video, args.time_offset,args.fps
            )
            print(f"\n Analyse orientation: {quaternion_time:.2f}s")
        except Exception as e:
            print(f"ERROR :  Orientation: {e}")
            quaternion_time = 0
        
        # Location Processing
        try:
            location_video, location_time = gpsSmartphone(smartphone_gps_file_path , folder_name, sensor_smartphone_gps_file_path,
                         corrected_video_start_time, corrected_video_end_time, end_video, args.time_offset, args.fps
            )
            print(f"\n Analyse gps smartphone: {location_time:.2f}s")
        except Exception as e:
            print(f"ERROR :  Orientation: {e}")
            location_time = 0


        # Add EXIF
        createexif_time = AddCoordsToFrames(images_path, gps_path)
        print(f"\n Creating EXIF: {createexif_time:.2f}s")
        
        # Sparse Reconstruction
        if os.path.exists(mask_path) and len(os.listdir(mask_path)) > 0:
            colmapSparse_time = ColmapSparseWithMask(dataset_path)
        else:
            colmapSparse_time = ColmapSparse(dataset_path)
        print(f"\n Sparse Reconstruction: {colmapSparse_time:.2f}s")

        # Dense Reconstruction
        colmapDense_time = ColmapDense(dataset_path)
        print(f"\n Dense Reconstruction : {colmapDense_time:.2f}s")
        
        # 10. Conversion and Georeferencement
        ColmapFusedConvert(dataset_path)
        CopyFiles(dataset_path)
        ModelEcef(dataset_path, gps_path)
        ConvertEcefToWgs(dataset_path, pcd_wgs, folder_name, args.output_crs)
        print(f"\n Ending GeoReferencement")
        
        # 11. Generating Synthesis
        GenerateSynthesis(
            dataset_path, project_path, time_start_processing, folder_name,
            extraction_time, maskcreate_time, analyseGPS_time, quaternion_time,location_time,
            createexif_time, colmapSparse_time, colmapDense_time
        )
        
        # 12. Moving processed video file
        MoveToProcessedVideos(video_path,processed_videos_path)
        
        print(f"\n End processing for : {folder_name}")
    
    print("\n" + "="*80)
    print(f"Ending Main Processing  - {datetime.now()}")
    print("="*80)


if __name__ == "__main__":
    main()