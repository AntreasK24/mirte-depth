import numpy as np
import cv2 as cv
import onnxruntime as ort


def load_session(model_path, providers):
    avail = ort.get_available_providers()
    use = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(model_path, sess_options=opts, providers=use)


class WristDepth:
    needs_fx = True

    def __init__(self, session, input_hw=None):
        self.session = session
        shape = {i.name: i.shape for i in session.get_inputs()}["pixel_values"]
        if input_hw is None:
            input_hw = (int(shape[2]),int(shape[3]))
        self.in_h, self.in_w = input_hw

    def predict(self, rgb, fx_px):
        h, w = rgb.shape[:2]
        s = min(self.in_w / w, self.in_h / h)
        nw, nh = round(w*s), round(h*s)
        x0,y0 =  (self.in_w - nw) // 2 , (self.in_h - nh) //2

        canvas = np.zeros((self.in_h, self.in_w, 3), np.uint8)
        canvas[y0:y0 + nh, x0:x0 + nw] = cv.resize(rgb, (nw, nh), interpolation=cv.INTER_AREA)
        # contiguous copy: onnxruntime-gpu 1.24 (Jetson) segfaults on a transposed view
        pixels = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        focal = np.array([fx_px * nw / w], np.float32)

        depth = self.session.run(["depth_meters"], {"pixel_values":pixels, "f_px":focal})[0]
        depth = np.squeeze(depth).astype(np.float32)[y0:y0 + nh, x0:x0 + nw]

        bad = ~np.isfinite(depth) | (depth <= 0)
        depth[bad] = 0.0
        out = cv.resize(depth, (w, h), interpolation=cv.INTER_LINEAR)
        bad_up = cv.resize(bad.astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)
        out[bad_up > 0] = np.nan
        return out


class DepthAnythingV2:
    needs_fx = False
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, model_id, input_hw=(364,476)):
        import torch
        from transformers import AutoModelForDepthEstimation
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        self.input_hw = tuple(input_hw)
        self.mean = torch.tensor(self.MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.STD, device=self.device).view(1, 3, 1, 1)

    def predict(self, rgb, fx_px):
        torch, F = self.torch , self.torch.nn.functional
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).to(self.device).permute(2,0,1)[None].float() / 255.0
        x = F.interpolate(x, size=self.input_hw, mode='bilinear',align_corners=False)
        x = (x - self.mean) / self.std
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.float16,enabled=self.device == "cuda"):
            d = self.model(pixel_values=x).predicted_depth   
        d = F.interpolate(d[:,None].float(),size=(h,w),mode="bilinear",align_corners=False)
        out = d[0,0].cpu().numpy().astype(np.float32)
        out[~np.isfinite(out) | (out <= 0)] = np.nan
        return out

class Yolo26Depth:
    needs_fx = False

    def __init__(self,model_path, imgsz = 768, device = "0", half = True):
        from ultralytics import YOLO
        self.model = YOLO(model_path, task="depth")
        self.imgsz = imgsz
        self.device = device
        self.half = half

    def predict(self, rgb, fx_px=None):
        h,w = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        r = self.model.predict(bgr, imgsz=self.imgsz, device=self.device, half = self.half, verbose = False)[0]
        d = r.depth.data.cpu().numpy().astype(np.float32)
        if d.shape != (h,w):
            d = cv.resize(d, (w,h), interpolation=cv.INTER_LINEAR)
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        return d