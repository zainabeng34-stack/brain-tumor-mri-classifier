"""
واجهة Gradio مستقلة لمشروع تصنيف أورام الدماغ.

التشغيل:
    1. دربي النموذج بالنوتبوك وحمّلي الملف brain_tumor_efficientnet_b0.pth
    2. حطي الملف بنفس مجلد هذا الملف
    3. pip install -r requirements.txt
    4. python app.py

ينفع هم للرفع على Hugging Face Spaces.
"""
import os

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import cm
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0

MODEL_PATH = os.environ.get("MODEL_PATH", "brain_tumor_efficientnet_b0.pth")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLASSES_AR = {"glioma": "ورم دبقي", "meningioma": "ورم سحائي",
              "notumor": "ماكو ورم", "pituitary": "ورم الغدة النخامية"}

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path):
    ckpt = torch.load(path, map_location=device)
    classes = ckpt["classes"]
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), classes, ckpt.get("img_size", 224)


class GradCAM:
    """يحسب خريطة حرارية توضح أي أجزاء الصورة أثرت على قرار النموذج."""

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations, self.gradients = None, None
        target_layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.activations = output.detach()
        output.register_hook(lambda grad: setattr(self, "gradients", grad.detach()))

    def __call__(self, x, class_idx=None):
        out = self.model(x)
        probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(probs.argmax())
        self.model.zero_grad()
        out[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), probs, class_idx


model, CLASSES, IMG_SIZE = load_model(MODEL_PATH)
gradcam = GradCAM(model, model.features[-1])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def overlay_heatmap(pil_img, cam, alpha=0.45):
    img = np.asarray(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    heat = cm.jet(cam)[..., :3]
    mixed = (1 - alpha) * img + alpha * heat
    return Image.fromarray(np.uint8(np.clip(mixed, 0, 1) * 255))


CONFIDENCE_THRESHOLD = 0.60  # أقل من هذي النسبة = النموذج غير متأكد


def predict(pil_img):
    if pil_img is None:
        return None, None, ""
    pil_img = pil_img.convert("RGB")
    x = eval_tf(pil_img).unsqueeze(0).to(device)
    cam, probs, pred = gradcam(x)
    labels = {f"{c} ({CLASSES_AR.get(c, c)})": float(p) for c, p in zip(CLASSES, probs)}
    top = float(probs[pred])
    if top < CONFIDENCE_THRESHOLD:
        note = (f"⚠️ النموذج غير متأكد: أعلى نسبة {top*100:.0f}% بس. "
                "النتيجة غير موثوقة، وممكن تكون الصورة مختلفة عن الصور اللي تدرب عليها.")
    else:
        note = f"✅ النموذج واثق ({top*100:.0f}%): {CLASSES[pred]} ({CLASSES_AR.get(CLASSES[pred], '')})"
    return labels, overlay_heatmap(pil_img, cam), note


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="صورة MRI للدماغ"),
    outputs=[gr.Label(num_top_classes=4, label="النتيجة"),
             gr.Image(type="pil", label="Grad-CAM: وين ركّز النموذج"),
             gr.Textbox(label="مدى ثقة النموذج")],
    title="🧠 Brain Tumor MRI Classifier",
    description="ارفع صورة رنين للدماغ والنموذج يصنفها لأربع فئات، ويوضح المنطقة اللي اعتمد عليها. "
                "⚠️ مشروع تعليمي، مو أداة تشخيص طبي.",
)

if __name__ == "__main__":
    demo.launch()
