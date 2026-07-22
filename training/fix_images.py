from PIL import Image
import os

input_folder = '/Users/teymurrishani/Desktop/Labeling pics'
output_folder = '/Users/teymurrishani/Desktop/output'

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith('.jpg') or filename.lower().endswith('.jpeg'):
        img = Image.open(os.path.join(input_folder, filename))
        img = img.convert('RGB')
        # This strips EXIF and saves with actual rotation applied
        img.save(os.path.join(output_folder, filename), 'JPEG', quality=95)
        print(f'Fixed: {filename}')

print('Done')