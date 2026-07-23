import torch
import os

INPUT_PATH = 'D:/Code/cann/data/input/input.bin'
OUTPUT_DIR = 'D:/Code/cann/data/input/'

NAMES = ['value', 'spatial_shape', 'level_start_index', 'location', 'attn_weight', 'grad_output']

data = torch.load(INPUT_PATH, map_location='cpu', weights_only=False)
print(f'len(data) = {len(data)}')

for i in range(6):
    t = data[i]
    name = NAMES[i]
    if t.dtype == torch.int64:
        t = t.to(torch.int32)
    t = t.contiguous().cpu()
    output_path = os.path.join(OUTPUT_DIR, f'{name}.bin')
    with open(output_path, 'wb') as f:
        f.write(t.numpy().tobytes())
    print(f'Saved {output_path}: shape={tuple(t.shape)} dtype={t.dtype} bytes={t.numpy().nbytes}')

print('Done.')
