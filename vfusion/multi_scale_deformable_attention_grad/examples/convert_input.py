import torch
import os

INPUT_DIR = './'
OUTPUT_DIR = './data/'

NAMES = ['value', 'spatial_shape', 'level_start_index', 'location', 'attn_weight', 'grad_output']

os.makedirs(OUTPUT_DIR, exist_ok=True)

for name in NAMES:
    input_path = os.path.join(INPUT_DIR, f'{name}.bin')
    t = torch.load(input_path, map_location='cpu', weights_only=False)
    if t.dtype == torch.int64:
        t = t.to(torch.int32)
    t = t.contiguous().cpu()
    output_path = os.path.join(OUTPUT_DIR, f'{name}.bin')
    with open(output_path, 'wb') as f:
        f.write(t.numpy().tobytes())
    print(f'Converted {name}: shape={tuple(t.shape)} dtype={t.dtype} bytes={t.numpy().nbytes}')

print('Done.')
