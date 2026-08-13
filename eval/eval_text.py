""" This code evaluates the visibility of text in images generated. It uses EasyOCR to extract text from images and compares it with the expected text from prompts."""
import os
import re
import pandas as pd
from PIL import Image
from tqdm import tqdm
import easyocr
from difflib import SequenceMatcher
import itertools
import json
from collections import defaultdict
import argparse

# --- Utility Functions ---
def extract_quoted_text(prompt):
    matches = re.findall(r"'([^']+)'", prompt)
    return " ".join(matches) if matches else prompt  # fallback to full prompt if no matches

def compute_similarity_score(pred, target):
    ratio = SequenceMatcher(None, pred.lower(), target.lower()).ratio()
    return ratio

def extract_text(image_path, reader):
    # detail=0 returns only the recognized text strings
    result = reader.readtext(image_path, detail=0)
    return " ".join(result)

def evaluate_image(image_path, prompt, reader):
    try:
        # The expected text to be visible (quoted part of the prompt)
        visible_text = extract_quoted_text(prompt)
        
        # Text extracted by EasyOCR
        image_text = extract_text(image_path, reader)
        
        # Compute the similarity score
        return compute_similarity_score(image_text, visible_text)
    except Exception as e:
        print(f"[Error] {image_path}: {e}")
        return None

def main(args):
    print(args.path)
    EXPERIMENT_ROOT = args.path
    MODEL = args.model
    OUTPUT_CSV = f'{MODEL}_visibility_ratings.csv'
    
    # --- Determine Image Types (e.g., ablation modes) ---
    first_prompt_dir = next((d for d in os.listdir(EXPERIMENT_ROOT)
                             if os.path.isdir(os.path.join(EXPERIMENT_ROOT, d))), None)
    if first_prompt_dir is None:
        raise FileNotFoundError(f"Could not find experiment structure in {EXPERIMENT_ROOT}")
    first_prompt_path = os.path.join(EXPERIMENT_ROOT, first_prompt_dir)
    print(first_prompt_path)

    IMAGE_TYPES = sorted(d for d in os.listdir(first_prompt_path)
                         if os.path.isdir(os.path.join(first_prompt_path, d)))
    if not IMAGE_TYPES:
        raise FileNotFoundError(f"No mode subdirectories found in: {first_prompt_path}")

    # --- Initialize EasyOCR ---
    # Using 'en' for English and gpu=True for acceleration
    print("Loading EasyOCR...")
    reader = easyocr.Reader(['en'], gpu=True)

    # --- Load Prompt Data ---
    # Prefer 'results_log.json' at the experiment root; fall back to per-prompt metadata.json
    log_path = os.path.join(EXPERIMENT_ROOT, 'results_log.json')
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        print(f"results_log.json not found, building from per-prompt metadata.json files")
        data = {}
        for d in sorted(os.listdir(EXPERIMENT_ROOT)):
            meta_path = os.path.join(EXPERIMENT_ROOT, d, 'metadata.json')
            if os.path.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                data[d] = meta.get('positive', meta.get('prompt'))
        if not data:
            raise FileNotFoundError(
                f"No prompt data found at {log_path} and no metadata.json files in prompt subdirs"
            )
    
    results = []
    print("Starting evaluation...")

    # --- Run Evaluation ---
    # Iterate through each prompt's directory
    for prompt_dir in tqdm(os.listdir(EXPERIMENT_ROOT)):
        prompt_path = os.path.join(EXPERIMENT_ROOT, prompt_dir)
        
        if not os.path.isdir(prompt_path):
            continue

        # Get prompt text from the loaded data
        if prompt_dir not in data:
            print(f"[Warning] Prompt data not found for directory: {prompt_dir}. Skipping.")
            continue
            
        prompt = data[prompt_dir]
        row = {'prompt': prompt}

        # Iterate through each image type (ablation mode) for the current prompt
        for mode in IMAGE_TYPES:
            mode_dir = os.path.join(prompt_path, mode)
            jpgs = sorted(f for f in os.listdir(mode_dir) if f.endswith('.jpg')) if os.path.isdir(mode_dir) else []
            img_path = os.path.join(mode_dir, jpgs[0]) if jpgs else None

            if img_path is not None:
                score = evaluate_image(img_path, prompt, reader)
                row[mode] = score
            else:
                row[mode] = None
                print(f"[Warning] No .jpg found in: {mode_dir}")

        results.append(row)

    # --- Save Results ---
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved results to {OUTPUT_CSV}")

    # --- Print Stats ---
    print("\n--- Overall Averages ---")
    print(df[IMAGE_TYPES].mean())
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate text visibility in generated images using EasyOCR.")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g., FLUX) for output file naming.")
    parser.add_argument("--path", type=str, required=True, help="Root directory path for experiments (e.g., /path/to/layer_ablations).")
    args = parser.parse_args()
    main(args)