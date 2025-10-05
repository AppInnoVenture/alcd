
import os
import cv2
import torch
from torch.utils.data import Dataset
from albumentations.pytorch import ToTensorV2
from albumentations import Compose, HorizontalFlip, VerticalFlip, RandomRotate90, Resize, Normalize

class CraterDataset(Dataset):
    def __init__(self, image_dir, mask_dir, augment=False, preload=True):
        self.image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.lower().endswith('.png')])
        self.mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.lower().endswith('.png')])
        assert len(self.image_paths) == len(self.mask_paths), "Mismatch images/masks"

        self.augment = augment
        self.preload = preload

        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)

        self.base_transform = Compose([
            Resize(512, 512),
            Normalize(mean=imagenet_mean, std=imagenet_std),
            ToTensorV2()
        ])

        if augment:
            self.aug_transform = Compose([
                HorizontalFlip(),
                VerticalFlip(),
                RandomRotate90(),
                Resize(512, 512),
                Normalize(mean=imagenet_mean, std=imagenet_std),
                ToTensorV2()
            ])
        else:
            self.aug_transform = self.base_transform

        if self.preload:
            print("📥 Preloading images and masks into RAM...")
            self.images = []
            self.masks = []
            for img_path, mask_path in zip(self.image_paths, self.mask_paths):
                img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = (mask > 127).astype('float32')
                self.images.append(img)
                self.masks.append(mask)
            print(f"✅ Preloaded {len(self.images)} images/masks")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        if self.preload:
            img, mask = self.images[idx], self.masks[idx]
        else:
            img = cv2.cvtColor(cv2.imread(self.image_paths[idx]), cv2.COLOR_BGR2RGB)
            mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
            mask = (mask > 127).astype('float32')

        transform = self.aug_transform if self.augment else self.base_transform
        augmented = transform(image=img, mask=mask)
        image = augmented['image']
        mask = augmented['mask'].unsqueeze(0)
        filename = os.path.basename(self.image_paths[idx])
        return image, mask, filename


    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype('float32')
        augmented = self.transform(image=img, mask=mask)
        image = augmented['image']
        mask = augmented['mask'].unsqueeze(0)
        filename = os.path.basename(self.image_paths[idx])
        return image, mask, filename
