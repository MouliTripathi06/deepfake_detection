import torch
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import cv2 

def gradcam_explain(model, input_tensor, orig_img, target_class=1):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    target_layers = [model.block12]
    cam = GradCAM(model=model, target_layers=target_layers)
    cam_map = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(target_class)])[0]
    # --- Resize cam_map to orig_img shape ---
    cam_map_resized = cv2.resize(cam_map, (orig_img.shape[1], orig_img.shape[0]))
    cam_vis = show_cam_on_image(orig_img / 255., cam_map_resized, use_rgb=True)
    return cam_vis
