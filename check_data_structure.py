"""检查.mat文件的数据结构"""
from scipy.io import loadmat
from pathlib import Path

dataset_name = 'SSE_Index'
data_path = Path('Benchmarks') / f'{dataset_name}.mat'

print(f'加载文件: {data_path}')
loaded = loadmat(str(data_path))

print('\n.mat文件中的所有键:')
for key in loaded.keys():
    if not key.startswith('__'):
        print(f'  {key}: {type(loaded[key])}')
        if hasattr(loaded[key], 'shape'):
            print(f'    shape: {loaded[key].shape}')
            print(f'    dtype: {loaded[key].dtype}')
        print(f'    内容预览: {loaded[key]}')
