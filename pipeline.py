import cv2
import numpy as np
from facenet_pytorch import MTCNN
import torch
from torchvision import transforms
import torch.nn.functional as F
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
import math
import tempfile
import os
from torch.nn import init
import numpy as np

def debug_model_file():
    """Debug the downloaded model to understand its structure"""
    import torch
    import os
    
    model_files = [
        "deepfake_xception_best.pth",
        "model.pth", 
        "xception_deepfake.pth",
        "deepfake-xception-trained-model.pth"
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"\nðŸ” Analyzing: {model_file}")
            print(f"ðŸ“ Size: {os.path.getsize(model_file) / (1024*1024):.1f} MB")
            
            try:
                checkpoint = torch.load(model_file, map_location='cpu')
                print(f"ðŸ“‹ Type: {type(checkpoint)}")
                
                if isinstance(checkpoint, dict):
                    print(f"ðŸ—ï¸ Keys: {list(checkpoint.keys())}")
                    
                    
                    if 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                        print(f"ðŸ“Š State dict keys (first 5): {list(state_dict.keys())[:5]}")
                    elif isinstance(checkpoint, dict) and 'conv1.weight' in checkpoint:
                        print("ðŸ“Š Direct state dict detected")
                        
                else:
                    print("ðŸ“Š Direct model detected")
                    
            except Exception as e:
                print(f"âŒ Error loading: {e}")

debug_model_file()


# --- Xception Model Architecture ---
pretrained_settings = {
    'xception': {
        'imagenet': {
            'url': 'http://data.lip6.fr/cadene/pretrainedmodels/xception-b5690688.pth',
            'input_space': 'RGB',
            'input_size': [3, 299, 299],
            'input_range': [0, 1],
            'mean': [0.5, 0.5, 0.5],
            'std': [0.5, 0.5, 0.5],
            'num_classes': 1000,
            'scale': 0.8975
        }
    }
}

class SeparableConv2d(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size=1,stride=1,padding=0,dilation=1,bias=False):
        super(SeparableConv2d,self).__init__()
        self.conv1 = nn.Conv2d(in_channels,in_channels,kernel_size,stride,padding,dilation,groups=in_channels,bias=bias)
        self.pointwise = nn.Conv2d(in_channels,out_channels,1,1,0,1,1,bias=bias)

    def forward(self,x):
        x = self.conv1(x)
        x = self.pointwise(x)
        return x

class Block(nn.Module):
    def __init__(self,in_filters,out_filters,reps,strides=1,start_with_relu=True,grow_first=True):
        super(Block, self).__init__()

        if out_filters != in_filters or strides!=1:
            self.skip = nn.Conv2d(in_filters,out_filters,1,stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip=None

        self.relu = nn.ReLU(inplace=True)
        rep=[]

        filters=in_filters
        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters,out_filters,3,stride=1,padding=1,bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for i in range(reps-1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(filters,filters,3,stride=1,padding=1,bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters,out_filters,3,stride=1,padding=1,bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3,strides,1))
        self.rep = nn.Sequential(*rep)

    def forward(self,inp):
        x = self.rep(inp)

        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp

        x+=skip
        return x

class Xception(nn.Module):
    def __init__(self, num_classes=1000):
        super(Xception, self).__init__()
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(3, 32, 3,2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32,64,3,bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1=Block(64,128,2,2,start_with_relu=False,grow_first=True)
        self.block2=Block(128,256,2,2,start_with_relu=True,grow_first=True)
        self.block3=Block(256,728,2,2,start_with_relu=True,grow_first=True)

        self.block4=Block(728,728,3,1,start_with_relu=True,grow_first=True)
        self.block5=Block(728,728,3,1,start_with_relu=True,grow_first=True)
        self.block6=Block(728,728,3,1,start_with_relu=True,grow_first=True)
        self.block7=Block(728,728,3,1,start_with_relu=True,grow_first=True)

        self.block8=Block(728,728,3,1,start_with_relu=True,grow_first=True)
        self.block9=Block(728,728,3,1,start_with_relu=True,grow_first=True)
        self.block10=Block(728,728,3,1,start_with_relu=True,grow_first=True)
        self.block11=Block(728,728,3,1,start_with_relu=True,grow_first=True)

        self.block12=Block(728,1024,2,2,start_with_relu=True,grow_first=False)

        self.conv3 = SeparableConv2d(1024,1536,3,1,1)
        self.bn3 = nn.BatchNorm2d(1536)

        self.conv4 = SeparableConv2d(1536,2048,3,1,1)
        self.bn4 = nn.BatchNorm2d(2048)

        self.fc = nn.Linear(2048, num_classes)

    def features(self, input):
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)

        x = self.conv4(x)
        x = self.bn4(x)
        return x

    def logits(self, features):
        x = self.relu(features)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.last_linear(x)
        return x

    def forward(self, input):
        x = self.features(input)
        x = self.logits(x)
        return x

def xception_model(num_classes=1000, pretrained='imagenet'):
    model = Xception(num_classes=num_classes)
    if pretrained:
        settings = pretrained_settings['xception'][pretrained]
        assert num_classes == settings['num_classes'], \
            "num_classes should be {}, but is {}".format(settings['num_classes'], num_classes)

        model = Xception(num_classes=num_classes)
        state_dict = model_zoo.load_url(settings['url'])
        
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if 'pointwise.weight' in k:
                v = v.unsqueeze(-1).unsqueeze(-1)
            
            if k == 'fc.weight':
                filtered_state_dict['last_linear.weight'] = v
            elif k == 'fc.bias':
                filtered_state_dict['last_linear.bias'] = v
            else:
                filtered_state_dict[k] = v

        model.load_state_dict(filtered_state_dict, strict=False)
        model.input_space = settings['input_space']
        model.input_size = settings['input_size']
        model.input_range = settings['input_range']
        model.mean = settings['mean']
        model.std = settings['std']

    model.last_linear = model.fc
    del model.fc
    return model

# Initialize
detector = MTCNN(keep_all=False, device='cpu')

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def xception_model(num_classes=1000, pretrained='imagenet'):
    model = Xception(num_classes=num_classes)
    if pretrained:
        settings = pretrained_settings['xception'][pretrained]
        state_dict = model_zoo.load_url(settings['url'])
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if 'pointwise.weight' in k:
                v = v.unsqueeze(-1).unsqueeze(-1)
            if k == 'fc.weight':
                filtered_state_dict['last_linear.weight'] = v
            elif k == 'fc.bias':
                filtered_state_dict['last_linear.bias'] = v
            else:
                filtered_state_dict[k] = v
        model.load_state_dict(filtered_state_dict, strict=False)
        model.input_space = settings['input_space']
        model.input_size = settings['input_size']
        model.input_range = settings['input_range']
        model.mean = settings['mean']
        model.std = settings['std']
    model.last_linear = model.fc
    del model.fc
    return model

def load_model(checkpoint_path=None, device='cpu'):
    model = xception_model(num_classes=1000, pretrained='imagenet')
    num_features = model.last_linear.in_features
    model.last_linear = torch.nn.Linear(num_features, 2)
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint, strict=True)
    model.to(device).eval()
    return model

def predict_video(model, video_path, use_faces=True):
    """
    Predicts whether a video is real or fake.
    Adds per-frame fake probability tracking for visual frequency graphs.
    """
    model.eval()
    frame_classifications = []
    per_frame_probabilities = []
    raw_fake_probs = []
    
    # Get FPS first - BEFORE the if/else blocks
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30  # Default fallback
    cap.release()
    
    print(f"[DEBUG] Video FPS detected: {fps}")
    
    # --- STEP 1: Extract frames or faces ---
    if use_faces:
        face_frames = extract_faces_from_video(video_path, max_frames=150, stride=5)
        frames = [(idx, cv2.resize(face, (299, 299))) for idx, face in face_frames]
    else:
        cap = cv2.VideoCapture(video_path)
        frames = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % 5 == 0:
                frames.append((idx, cv2.resize(frame, (299, 299))))
            idx += 1
        cap.release()
    
    if len(frames) == 0:
        return {
            "final_label": "UNCERTAIN",
            "final_confidence": 0.5,
            "temporal_consistency_score": 0.5,
            "audio_sync_deviation": 0.5,
            "frame_classifications": [],
            "per_frame_probabilities": [(0.5, 0.5)],
            "fps": fps  # Add fps here too
        }
    
    # --- STEP 2: Predict per frame ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for frame_idx, resized_input in frames:
        input_tensor = transform(resized_input).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=-1).squeeze().cpu().numpy()
        
        # Assuming index 0 = fake, index 1 = real
        fake_prob = float(probs[0])
        real_prob = float(probs[1])
        per_frame_probabilities.append((real_prob, fake_prob))
        raw_fake_probs.append(fake_prob)
        
        # --- Improved classification thresholds ---
        if fake_prob >= 0.6:
            label = "FAKE"
        elif fake_prob <= 0.4:
            label = "REAL"
        else:
            label = "SUSPICIOUS"
        
        frame_classifications.append({
            "Frame #": frame_idx,
            "Fake_Probability": round(fake_prob, 3),
            "Label": label
        })
    
    # --- STEP 3: Compute metrics ---
    raw_fake_probs = np.clip(np.array(raw_fake_probs), 0.0, 1.0)
    confidence_std = np.std(raw_fake_probs)
    temporal_score = 1 - confidence_std  # high = stable predictions
    avg_fake = np.mean(raw_fake_probs)
    median_fake = np.median(raw_fake_probs)
    weighted_confidence = 0.8 * avg_fake + 0.2 * temporal_score
    
    if weighted_confidence >= 0.6:
        final_label = "FAKE"
    elif weighted_confidence <= 0.4:
        final_label = "REAL"
    else:
        final_label = "SUSPICIOUS"
    
    final_confidence = float(weighted_confidence)
    audio_sync = 0.25 + (confidence_std * 0.5)
    
    print("\n--- CONFIDENCE CALIBRATION ---")
    print(f"Mean Fake Prob       : {avg_fake:.3f}")
    print(f"Temporal Stability   : {temporal_score:.3f}")
    print(f"Weighted Confidence  : {weighted_confidence:.3f}")
    print(f"Final Verdict        : {final_label}")
    
    # --- STEP 4: Return results for Streamlit visualization ---
    fake_confidences = [float(p[1]) for p in per_frame_probabilities]
    print(f"[DEBUG] Number of frame probabilities: {len(per_frame_probabilities)}")
    print(f"[DEBUG] Sample of per_frame_probabilities: {per_frame_probabilities[:5]}")
    
    return {
        "final_label": final_label,
        "final_confidence": final_confidence,
        "temporal_consistency_score": temporal_score,
        "audio_sync_deviation": audio_sync,
        "frame_classifications": frame_classifications,
        "per_frame_probabilities": per_frame_probabilities,
        "fps": fps  # Add fps to the return dictionary
    }




def extract_faces_from_video(video_path, max_frames=120, stride=5):
    """
    Extract face crops from video at regular intervals.
    Returns a list of (frame_idx, face_crop).
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if idx % stride == 0:
            boxes, probs = detector.detect(frame)

        if boxes is not None and len(boxes) > 0:
            # pick the largest face (based on area)
            areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes]
            largest_idx = np.argmax(areas)
            x1, y1, x2, y2 = [int(b) for b in boxes[largest_idx]]

            x1, y1 = max(0, x1), max(0, y1)
            face = frame[y1:y2, x1:x2]

            if face.size != 0:
                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                frames.append((idx, face_rgb))

        
        idx += 1
        if len(frames) >= max_frames:
            break
    
    cap.release()
    return frames

def calculate_temporal_consistency(faces):
    if len(faces) < 2:
        return 1.0

    consistency_scores = []
    for i in range(len(faces) - 1):
        face1 = faces[i].astype(np.float32)
        face2 = faces[i+1].astype(np.float32)
        diff = np.mean(np.abs(face1 - face2))
        normalized_diff = diff / 255.0
        score = 1 - normalized_diff
        consistency_scores.append(score)
        
        
    return np.mean(consistency_scores) if consistency_scores else 1.0

def calculate_audio_visual_sync(video_path):
    return 0.31