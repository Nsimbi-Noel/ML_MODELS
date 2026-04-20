# ============================================================
# Semi-Supervised Learning — STL-10 Dataset
# Required packages: pip install torch torchvision numpy matplotlib
# ============================================================

import torchvision.datasets as datasets
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt



# ============================================================
# SECTION 1: Download STL-10 Dataset
# ============================================================

print('Downloading STL-10 labeled data...')
labeled_data = datasets.STL10(
    root='./data',
    split='train',        # 5,000 labeled images
    download=True,
    transform=transforms.ToTensor()
)

print('\nDownloading STL-10 unlabeled data...')
unlabeled_data = datasets.STL10(
    root='./data',
    split='unlabeled',    # 100,000 unlabeled images
    download=True,
    transform=transforms.ToTensor()
)

print('\n=== STL-10 Dataset Info ===')
print(f'Labeled images:   {len(labeled_data)}')
print(f'Unlabeled images: {len(unlabeled_data)}')
print(f'Image size:       96x96 pixels, Color')
print(f'Classes:          {labeled_data.classes}')


# ============================================================
# SECTION 2: Explore and Visualize the Dataset
# ============================================================

classes = ['airplane', 'bird', 'car', 'cat', 'deer',
           'dog', 'horse', 'monkey', 'ship', 'truck']

labeled_count   = len(labeled_data)
unlabeled_count = len(unlabeled_data)
total           = labeled_count + unlabeled_count

print('=== Semi-Supervised Split ===')
print(f'Labeled:   {labeled_count:,}  ({labeled_count / total:.1%}) <- tiny!')
print(f'Unlabeled: {unlabeled_count:,} ({unlabeled_count / total:.1%}) <- most!')
print(f'Total:     {total:,}')

# Show sample labeled images
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
fig.suptitle('STL-10 — Sample LABELED Images (We know what these are)',
             fontsize=13, fontweight='bold', color='green')

for i in range(10):
    img, label = labeled_data[i * 50]
    img = img.permute(1, 2, 0).numpy()
    ax = axes[i // 5][i % 5]
    ax.imshow(img)
    ax.set_title(f'Label: {classes[label]}', fontsize=9, color='green')
    ax.axis('off')

plt.tight_layout()
plt.savefig('semi_supervised_labeled_samples.png', dpi=150, bbox_inches='tight')
print('Graph saved: semi_supervised_labeled_samples.png')
plt.show()


# ============================================================
# SECTION 3: Show Unlabeled Images (No Labels!)
# ============================================================

fig, axes = plt.subplots(2, 5, figsize=(14, 6))
fig.suptitle('STL-10 — Sample UNLABELED Images (We do NOT know what these are)',
             fontsize=13, fontweight='bold', color='red')

for i in range(10):
    img, _ = unlabeled_data[i * 100]
    img = img.permute(1, 2, 0).numpy()
    ax = axes[i // 5][i % 5]
    ax.imshow(img)
    ax.set_title('No Label — Unknown!', fontsize=9, color='red')
    ax.axis('off')

plt.tight_layout()
plt.savefig('semi_supervised_unlabeled_samples.png', dpi=150, bbox_inches='tight')
print('Graph saved: semi_supervised_unlabeled_samples.png')
plt.show()

print('\n=== Why This is SEMI-SUPERVISED ===')
print(f'{labeled_count:,} images  -> Algorithm KNOWS the class')
print(f'{unlabeled_count:,} images -> Algorithm must FIGURE IT OUT')
print(f'\nThe algorithm uses the {labeled_count:,} labeled images')
print(f'to help classify the {unlabeled_count:,} unlabeled ones!')
print('\nSEMI-SUPERVISED confirmed!')
