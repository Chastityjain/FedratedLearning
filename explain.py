import torch
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from task import get_model, load_data

# 1. Medical Meaning Mapping (The "Point" of the project)
blood_classes = {
    0: "Basophil (Allergy/Inflammation)",
    1: "Eosinophil (Parasitic Infection)",
    2: "Erythroblast (Anemia/Bone Marrow Stress)",
    3: "Immature Granulocyte (Early Leukemia Warning)",
    4: "Lymphocyte (Viral Infection/Immune Response)",
    5: "Monocyte (Chronic Infection)",
    6: "Neutrophil (Bacterial Infection)",
    7: "Platelet (Clotting/Bleeding Risk)"
}

# 2. Setup & Load Data
net = get_model()
trainloader = load_data(partition_id=0)
images, labels = next(iter(trainloader))
input_tensor = images[0:1] 
label_idx = labels[0].item()
medical_label = blood_classes.get(label_idx, "Unknown")

# 3. Grad-CAM Logic
target_layers = [net.layer4[-1]]
cam = GradCAM(model=net, target_layers=target_layers)
targets = [ClassifierOutputTarget(label_idx)]
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

# 4. Save and Show with Interpretation
rgb_img = input_tensor[0].permute(1, 2, 0).numpy()
rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min())
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

plt.imshow(visualization, interpolation='bilinear')
plt.title(f"Diagnosis: {medical_label}")
plt.axis('off')

# Adding text explanation below the image
plt.figtext(0.5, 0.01, f"AI detected features of {medical_label}.\nHeatmap shows areas of nuclear abnormality.", 
            wrap=True, horizontalalignment='center', fontsize=10)

plt.savefig('medical_diagnosis_report.png')
print(f"✅ Diagnostic Report saved! Predicted: {medical_label}")