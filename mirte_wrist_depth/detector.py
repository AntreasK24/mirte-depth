"""OWL-ViT / OWLv2 open-vocabulary detector (the one from t-funs3d's scripts/mirte/detect_grasp.py).

bgr image -> [dict(box=(x1, y1, x2, y2), score, label)] for the prompted classes.
"""
import cv2 as cv
import numpy as np


class Detector:
    def __init__(self, model="google/owlvit-base-patch32", classes=("cup",), threshold=0.15):
        import torch
        from transformers import AutoProcessor, Owlv2ForObjectDetection, OwlViTForObjectDetection
        self.torch = torch
        self.threshold = float(threshold)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.v2 = "owlv2" in model.lower()
        net = Owlv2ForObjectDetection if self.v2 else OwlViTForObjectDetection
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = net.from_pretrained(model, torch_dtype=self.dtype).to(self.device).eval()
        ip = self.processor.image_processor          # OWL-ViT: stretch to 768x768, CLIP mean / std
        self.in_hw = (ip.size["height"], ip.size["width"])
        self.mean = torch.tensor(ip.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=self.device).view(1, 3, 1, 1)
        self.set_classes(classes)

    def set_classes(self, classes):
        """New prompts without reloading the model; tokenised once, reused every frame."""
        self.classes = list(classes)
        self.text = self.processor(text=[[f"a photo of a {c}" for c in self.classes]],
                                   return_tensors="pt").to(self.device)

    def _pixels(self, bgr):
        torch = self.torch
        if self.v2:                                   # OWLv2 pads to a square: use its processor
            px = self.processor(images=cv.cvtColor(bgr, cv.COLOR_BGR2RGB),
                                return_tensors="pt")["pixel_values"]
            return px.to(self.device, self.dtype)
        x = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).to(self.device)
        x = x.permute(2, 0, 1)[None].float() / 255.0
        x = torch.nn.functional.interpolate(x, size=self.in_hw, mode="bicubic",
                                            align_corners=False).clamp(0, 1)
        return ((x - self.mean) / self.std).to(self.dtype)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        text = self.text                              # set_classes may swap it from another thread
        with self.torch.inference_mode():
            out = self.model(input_ids=text["input_ids"], attention_mask=text["attention_mask"],
                             pixel_values=self._pixels(bgr))
        out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        size = (max(h, w), max(h, w)) if self.v2 else (h, w)   # OWLv2 boxes are on the padded square
        r = self.processor.image_processor.post_process_object_detection(
            out, threshold=self.threshold, target_sizes=[size])[0]
        classes = self.classes
        return [dict(box=tuple(float(c) for c in b), score=float(s), label=classes[int(i)])
                for b, s, i in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist())
                if int(i) < len(classes)]
