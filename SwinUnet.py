"""
===============================================================================
Title      : Leather-Carbonization-SwinUNet
Author     : Surya Prakash S, Vasanth S

The code performs:
- Dataset loading
- Image preprocessing
- SwinUNet training/inference
- Performance evaluation
- Feature extraction

Python Version : 3.9+
Framework      : PyTorch
===============================================================================
"""
import os, time, glob
from PIL import Image
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import timm
from skimage.feature import graycomatrix, graycoprops

# -------- Config --------
IMG_DIR = "Set"
MASK_DIR = "Set_Masks"
RESULTS_DIR = "results_vis"
CSV_PATH = "results.csv"

INPUT_SIZE = (224, 224)
BATCH_SIZE = 4
EPOCHS = 8
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESH = 0.5
PX_TO_MM = 0.16  

os.makedirs(RESULTS_DIR, exist_ok=True)

# -------- Dataset --------
class LeatherDataset(Dataset):
    def __init__(self, img_dir, mask_dir, input_size=(224,224)):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.input_size = input_size
        imgs = []
        for ext in ("*.png","*.jpg","*.jpeg"):
            imgs.extend(glob.glob(os.path.join(img_dir, ext)))
        self.image_paths = []
        for p in sorted(imgs, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]) if os.path.splitext(os.path.basename(x))[0].isdigit() else x):
            base = os.path.splitext(os.path.basename(p))[0]
            maskp = os.path.join(mask_dir, f"{base}_mask.png")
            if os.path.exists(maskp):
                self.image_paths.append((p, maskp))
        self.img_tf = T.Compose([T.Resize(input_size), T.ToTensor()])
        self.mask_tf = T.Compose([T.Resize(input_size, interpolation=T.InterpolationMode.NEAREST), T.ToTensor()])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        p, mp = self.image_paths[idx]
        pil_img = Image.open(p).convert("RGB")
        pil_mask = Image.open(mp).convert("L")
        img_t = self.img_tf(pil_img)
        mask_t = self.mask_tf(pil_mask)
        mask_t = (mask_t > 0.5).float()
        return {
            "image_tensor": img_t,
            "mask_tensor": mask_t,
            "img_name": os.path.basename(p),
            "orig_size": pil_img.size,  # (W,H)
            "img_path": p
        }

# -------- Model --------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, padding=p)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self,x): return self.act(self.bn(self.conv(x)))

class SwinUNetBinary(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()
        c0, c1, c2, c3 = chs[0], chs[1], chs[2], chs[3]

        self.l3 = nn.Conv2d(c3, 256, 1)
        self.l2 = nn.Conv2d(c2, 256, 1)
        self.l1 = nn.Conv2d(c1, 128, 1)
        self.l0 = nn.Conv2d(c0, 64, 1)

        self.up3 = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.dec3 = nn.Sequential(ConvBNReLU(256+256, 256), ConvBNReLU(256,256))

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = nn.Sequential(ConvBNReLU(128+128, 128), ConvBNReLU(128,128))

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = nn.Sequential(ConvBNReLU(64+64, 64), ConvBNReLU(64,64))

        self.head = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            ConvBNReLU(64, 32),
            nn.Conv2d(32, 1, 1)
        )

    def _ensure_nchw(self, t):
        if t.dim() == 4 and t.shape[1] < t.shape[3]:
            return t.permute(0, 3, 1, 2).contiguous()
        return t

    def forward(self, x):
        fts = self.encoder(x)
        fts = [self._ensure_nchw(f) for f in fts]
        c0, c1, c2, c3 = fts[0], fts[1], fts[2], fts[3]

        p3 = self.l3(c3)
        p2 = self.l2(c2)
        p1 = self.l1(c1)
        p0 = self.l0(c0)

        x = self.up3(p3)
        x = torch.cat([x, p2], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, p1], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, p0], dim=1)
        x = self.dec1(x)

        logits = self.head(x)
        return logits

# -------- Loss --------
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.6, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.w = bce_weight
        self.smooth = smooth
    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1,2,3))
        union = probs.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
        dice = 1 - ((2*inter + self.smooth) / (union + self.smooth)).mean()
        return self.w * bce + (1 - self.w) * dice

# -------- Utils --------
def estimate_haz_width(carbon_mask):
    if carbon_mask.sum() == 0:
        return 0.0
    cm = (carbon_mask>0).astype(np.uint8) * 255
    edges = cv2.Canny(cm, 100, 200)
    if edges.sum() == 0:
        return 0.0
    inv = (cm == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    band = cv2.dilate(edges, np.ones((5,5),np.uint8), iterations=1) > 0
    vals = dist[band]
    maxd = float(vals.max()) if vals.size>0 else float(dist.max())
    return float(2.0 * maxd) * PX_TO_MM  # Convert to mm

def make_haz_band(carbon_mask, max_px=10):
    cm = (carbon_mask>0).astype(np.uint8)
    if cm.sum()==0:
        return np.zeros_like(cm, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*max_px+1, 2*max_px+1))
    dil = cv2.dilate(cm, kernel, iterations=1)
    band = (dil - cm)
    band[band<0] = 0
    return (band>0).astype(np.uint8)

def compute_glcm_features(gray_img, region_mask):
    if region_mask.shape != gray_img.shape:
        region_mask = cv2.resize(region_mask, (gray_img.shape[1], gray_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if region_mask.sum() > 50:
        roi = gray_img.copy(); roi[region_mask==0]=0
    else:
        roi = gray_img
    levels = 32
    roi_q = (roi.astype(np.float32) / 255.0 * (levels-1)).astype(np.uint8)
    dists = [1]; angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    try:
        glcm = graycomatrix(roi_q, distances=dists, angles=angles, levels=levels, symmetric=True, normed=True)
        contrast = float(graycoprops(glcm, 'contrast').mean())
        homogeneity = float(graycoprops(glcm, 'homogeneity').mean())
        energy = float(graycoprops(glcm, 'energy').mean())
    except Exception:
        contrast = homogeneity = energy = 0.0
    return contrast, homogeneity, energy

def color_overlay(orig_bgr, carbon_mask, haz_band):
    if carbon_mask.shape[:2] != orig_bgr.shape[:2]:
        carbon_mask = cv2.resize(carbon_mask, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    if haz_band.shape[:2] != orig_bgr.shape[:2]:
        haz_band = cv2.resize(haz_band, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

    out = orig_bgr.copy()
    red = (0,0,255); blue=(255,0,0)
    red_layer = np.zeros_like(out); blue_layer=np.zeros_like(out)
    red_layer[carbon_mask>0] = red
    blue_layer[haz_band>0] = blue
    out = cv2.addWeighted(out, 0.7, red_layer, 0.3, 0)
    out = cv2.addWeighted(out, 0.85, blue_layer, 0.15, 0)
    cv2.rectangle(out, (8,8), (210,96), (255,255,255), -1)
    cv2.putText(out, "Legend:", (18,28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)
    cv2.rectangle(out,(20,44),(40,64),red,-1); cv2.putText(out,"HAZ",(50,60),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    cv2.rectangle(out,(20,68),(40,88),blue,-1); cv2.putText(out,"Carbonization",(50,86),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    return out

# -------- Metrics --------
def compute_metrics(pred_mask, true_mask, threshold=0.5):
    pred_bin = (pred_mask > threshold).astype(np.uint8)
    true_bin = true_mask.astype(np.uint8)
    if pred_bin.shape != true_bin.shape:
        true_bin = cv2.resize(true_bin, (pred_bin.shape[1], pred_bin.shape[0]), interpolation=cv2.INTER_NEAREST)
    inter = np.logical_and(pred_bin, true_bin).sum()
    union = np.logical_or(pred_bin, true_bin).sum()
    acc = (pred_bin == true_bin).sum() / np.prod(pred_bin.shape)
    iou = inter / union if union>0 else 0.0
    dice = 2*inter / (pred_bin.sum()+true_bin.sum()) if (pred_bin.sum()+true_bin.sum())>0 else 0.0
    return acc, iou, dice

# -------- Train & Validate --------
def train_one_epoch(model, loader, optim, criterion):
    model.train()
    running = 0.0
    for batch in tqdm(loader, desc="Train", leave=False):
        imgs = batch["image_tensor"].to(DEVICE)
        masks = batch["mask_tensor"].to(DEVICE)
        optim.zero_grad()
        logits = model(imgs)
        if logits.shape[-2:] != masks.shape[-2:]:
            masks_res = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
        else:
            masks_res = masks
        loss = criterion(logits, masks_res)
        loss.backward()
        optim.step()
        running += loss.item()
    return running / max(1, len(loader))

def validate(model, loader, criterion):
    model.eval()
    running=0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            imgs = batch["image_tensor"].to(DEVICE)
            masks = batch["mask_tensor"].to(DEVICE)
            logits = model(imgs)
            if logits.shape[-2:] != masks.shape[-2:]:
                masks_res = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
            else:
                masks_res = masks
            running += criterion(logits, masks_res).item()
    return running / max(1, len(loader))

# -------- Main --------
def main():
    print("Device:", DEVICE)
    ds = LeatherDataset(IMG_DIR, MASK_DIR, input_size=INPUT_SIZE)
    if len(ds) == 0:
        raise RuntimeError("No image-mask pairs found in Set/ and Set_Masks/")
    
    val_len = max(1, int(0.2 * len(ds)))
    train_len = len(ds) - val_len
    train_set, val_set = random_split(ds, [train_len, val_len], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = SwinUNetBinary().to(DEVICE)
    criterion = BCEDiceLoss(bce_weight=0.7)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    mse_loss = nn.MSELoss()
    train_log = {"epoch": [], "train_loss": [], "val_loss": [], "train_mse": [], "val_mse": []}
    best_val = 1e9
    best_path = None
    for epoch in range(1, EPOCHS+1):
        t0 = time.time()

        
        model.train()
        total_train_loss, total_train_mse = 0, 0
        for batch in train_loader:
            x, y = batch["image_tensor"].to(DEVICE), batch["mask_tensor"].to(DEVICE)

            optimizer.zero_grad()
            pred = model(x)

            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            total_train_mse += mse_loss(torch.sigmoid(pred), y).item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_train_mse  = total_train_mse / len(train_loader)

        
        model.eval()
        total_val_loss, total_val_mse = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                x, y = batch["image_tensor"].to(DEVICE), batch["mask_tensor"].to(DEVICE)
                pred = model(x)
                total_val_loss += criterion(pred, y).item()
                total_val_mse  += mse_loss(torch.sigmoid(pred), y).item()

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_mse  = total_val_mse / len(val_loader)

        dt = time.time() - t0
        print(f"Epoch {epoch}/{EPOCHS} | Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f} | Train MSE {avg_train_mse:.6f} | Val MSE {avg_val_mse:.6f} | {dt:.1f}s")

        train_log["epoch"].append(epoch)
        train_log["train_loss"].append(avg_train_loss)
        train_log["val_loss"].append(avg_val_loss)
        train_log["train_mse"].append(avg_train_mse)
        train_log["val_mse"].append(avg_val_mse)

        if avg_val_loss < best_val:
            best_val = avg_val_loss
            best_path = "swin_unet_binary.pth"
            torch.save(model.state_dict(), best_path)
            print("Saved best checkpoint:", best_path)

    pd.DataFrame(train_log).to_csv("mse_log.csv", index=False)
    print("Training log saved to mse_log.csv")

    if best_path and os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        print("Loaded best checkpoint.")

    model.eval()
    rows = []
    full_loader = DataLoader(ds, batch_size=1, shuffle=False)
    with torch.no_grad():
        for batch in tqdm(full_loader, desc="Infer"):
            img_t = batch["image_tensor"].to(DEVICE)
            img_name = batch["img_name"][0]
            img_path = batch["img_path"][0]

            orig_size = batch["orig_size"][0]
            if isinstance(orig_size, (tuple, list)) and len(orig_size) == 2:
                orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
            else:
                orig_w, orig_h = INPUT_SIZE  # fallback

            # Prediction
            logits = model(img_t)
            prob = torch.sigmoid(logits)[0,0].cpu().numpy()
            pred_small = (prob > THRESH).astype(np.uint8)
            pred_mask = cv2.resize(pred_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            prob_full = cv2.resize((prob*255).astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

            orig_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if orig_bgr is None:
                pil = Image.open(img_path).convert("RGB")
                orig_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

            # Carbonization metrics
            total_px = orig_h * orig_w
            carbon_px = int(pred_mask.sum())
            carbon_pct = (carbon_px / total_px) * 100.0 if total_px>0 else 0.0

            
            haz_px = estimate_haz_width(pred_mask)
            haz_mm = haz_px * 0.16

            # GLCM 
            gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
            contrast, homogeneity, energy = compute_glcm_features(gray, pred_mask)

            # Overlay 
            haz_band = make_haz_band(pred_mask, max_px=10)
            overlay = color_overlay(orig_bgr, pred_mask, haz_band)

            base = os.path.splitext(img_name)[0]
            cv2.imwrite(os.path.join(RESULTS_DIR, f"{base}_overlay.png"), overlay)
            cv2.imwrite(os.path.join(RESULTS_DIR, f"{base}_pred.png"), (pred_mask*255).astype(np.uint8))
            cv2.imwrite(os.path.join(RESULTS_DIR, f"{base}_prob.png"), prob_full)

            # Performance metrics 
            mask_t = batch["mask_tensor"][0,0].cpu().numpy()
            acc, iou, dice = compute_metrics(pred_mask, mask_t)

            # App. Results
            rows.append({
                "Image": img_name,
                "CarbonizedArea(%)": round(carbon_pct, 3),
                "HAZ_Width(mm)": round(haz_mm, 3),
                "Contrast": round(contrast, 3),
                "Homogeneity": round(homogeneity, 3),
                "Energy": round(energy, 3),
                "Accuracy": round(acc, 3),
                "IoU": round(iou, 3),
                "Dice": round(dice, 3)
            })

    df = pd.DataFrame(rows, columns=[
        "Image", "CarbonizedArea(%)", "HAZ_Width(mm)", "Contrast", 
        "Homogeneity", "Energy", "Accuracy", "IoU", "Dice"
    ])
    df.to_csv(CSV_PATH, index=False)
    print("Saved results:", CSV_PATH, "and visuals in", RESULTS_DIR)


if __name__=="__main__":
    main()
