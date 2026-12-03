================================================================================
Underwater24 Dataset Splits (Official FCNet Benchmark - 2,240 Total Images)
Generated with Seed: 42 (random.seed(42))
================================================================================

Partitioning Scheme: 70% Train / 15% Validation / 15% Test

1. TRAINING SET: 1,568 images (70.0%)
   - JSON format (relative paths): underwater24_train_relative.json
   - Plain text (one filename per line): underwater24_train_basenames.txt
   - JSON format (full original paths): underwater24_train_list.json

2. VALIDATION SET: 336 images (15.0%)
   - JSON format (relative paths): underwater24_val_relative.json
   - Plain text (one filename per line): underwater24_val_basenames.txt
   - JSON format (full original paths): underwater24_val_list.json

3. TEST SET: 336 images (15.0%) - 14,613 total ground-truth fish
   - JSON format (relative paths): underwater24_test_relative.json
   - Plain text (one filename per line): underwater24_test_basenames.txt
   - JSON format (full original paths): underwater24_test_list.json

Python Replication Code:
------------------------
import glob, os, random, json

img_paths = sorted(glob.glob('datasets/dataset/*.jpg'))
random.seed(42)
random.shuffle(img_paths)

n = len(img_paths)
train_list = img_paths[:int(0.7 * n)]
val_list   = img_paths[int(0.7 * n):int(0.7 * n) + int(0.15 * n)]
test_list  = img_paths[int(0.7 * n) + int(0.15 * n):]
================================================================================
