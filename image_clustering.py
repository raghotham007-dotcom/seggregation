import os
import argparse
import shutil
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tqdm import tqdm

def get_args():
    parser = argparse.ArgumentParser(description="Cluster images into 3 groups based on visual similarity.")
    parser.add_argument("--src", type=str, required=True, help="Path to the source directory containing images.")
    parser.add_argument("--dst", type=str, required=True, help="Path to the destination directory where groups will be created.")
    parser.add_argument("--extensions", nargs="+", default=[".jpg", ".jpeg", ".png", ".bmp", ".tiff"], help="List of image extensions to process.")
    return parser.parse_args()

def get_image_paths(src_dir, extensions):
    image_paths = []
    valid_exts = set(ext.lower() for ext in extensions)
    for root, _, files in os.walk(src_dir):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_exts:
                image_paths.append(os.path.join(root, file))
    return image_paths

def get_feature_extractor():
    # Load pre-trained ResNet18
    model = models.resnet18(pretrained=True)
    # Remove the classification head (fc layer)
    modules = list(model.children())[:-1]
    feature_extractor = nn.Sequential(*modules)
    feature_extractor.eval()
    
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    feature_extractor.to(device)
    
    return feature_extractor, device

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def extract_features(model, device, image_paths, transform, batch_size=32):
    features = []
    valid_paths = []
    
    print("Extracting features from images...")
    
    # Process in batches
    for i in tqdm(range(0, len(image_paths), batch_size)):
        batch_paths = image_paths[i:i + batch_size]
        batch_tensors = []
        current_batch_valid_paths = []

        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                tensor = transform(img)
                batch_tensors.append(tensor)
                current_batch_valid_paths.append(path)
            except Exception as e:
                print(f"Warning: Could not process {path}: {e}")
                continue
        
        if not batch_tensors:
            continue
            
        batch_stack = torch.stack(batch_tensors).to(device)
        
        with torch.no_grad():
            # passing through model -> (batch, 512, 1, 1)
            outputs = model(batch_stack)
            # flatten -> (batch, 512)
            outputs = outputs.view(outputs.size(0), -1)
            features.append(outputs.cpu().numpy())
            valid_paths.extend(current_batch_valid_paths)
            
    if features:
        features = np.vstack(features)
    else:
        features = np.array([])
        
    return features, valid_paths

def main():
    args = get_args()
    
    if not os.path.exists(args.src):
        print(f"Error: Source directory '{args.src}' does not exist.")
        return

    # Create destination directory if it doesn't exist
    os.makedirs(args.dst, exist_ok=True)
    
    image_paths = get_image_paths(args.src, args.extensions)
    if not image_paths:
        print("No images found in the source directory.")
        return
    
    print(f"Found {len(image_paths)} images.")
    
    model, device = get_feature_extractor()
    transform = get_transform()
    
    features, valid_image_paths = extract_features(model, device, image_paths, transform)
    
    if len(features) == 0:
        print("No features extracted.")
        return
        
    if len(features) < 3:
        print("Error: Not enough images to form 3 clusters. Need at least 3 images.")
        return

    # Optional: PCA for dimensionality reduction if feature vector is huge (ResNet18 is 512, which is okay, but PCA can help KMeans)
    # keeping it simple without PCA often works better for raw visual similarity unless dim is very high
    
    print("Clustering images into 3 groups...")
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(features)
    
    print("Organizing files...")
    for path, label in zip(valid_image_paths, labels):
        # Define group folder name
        group_folder = os.path.join(args.dst, f"group_{label}")
        os.makedirs(group_folder, exist_ok=True)
        
        # Define destination path
        filename = os.path.basename(path)
        dest_path = os.path.join(group_folder, filename)
        
        # Handle duplicate filenames
        if os.path.exists(dest_path):
            base, ext = os.path.splitext(filename)
            dest_path = os.path.join(group_folder, f"{base}_{label}{ext}")
            
        try:
            shutil.copy2(path, dest_path)
        except Exception as e:
            print(f"Failed to copy {path}: {e}")
            
    print("Done! Images have been categorized.")

if __name__ == "__main__":
    main()
