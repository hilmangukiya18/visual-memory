"""Lazy model adapters: importing the viewer never imports PyTorch or SAM 2."""
import math

from .core import clip_box, iou


class Detector:
    def __init__(self, threshold=0.25):
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.torch = torch
        self.name = "IDEA-Research/grounding-dino-tiny"
        self.processor = AutoProcessor.from_pretrained(self.name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.name, disable_custom_kernels=True).to("cuda").eval()
        self.threshold = threshold

    def detect(self, image, labels):
        result = []
        # Separate prompts retain an unambiguous requested label for each box.
        for label in labels:
            inputs = self.processor(images=image, text=label.rstrip(".") + ".", return_tensors="pt").to("cuda")
            with self.torch.inference_mode():
                output = self.model(**inputs)
            predictions = self.processor.post_process_grounded_object_detection(
                output, input_ids=inputs.input_ids, threshold=self.threshold,
                text_threshold=0.25, target_sizes=[(image.height, image.width)])[0]
            kept = []
            for index in predictions["scores"].argsort(descending=True).tolist():
                box = clip_box(predictions["boxes"][index].cpu().tolist(), image.width, image.height)
                if box is not None and all(iou(box, old["box"]) < 0.5 for old in kept):
                    kept.append({"label": label, "box": box, "score": predictions["scores"][index].item()})
            result.extend(kept)
        return result


class Appearance:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.name = "facebook/dinov2-small"
        self.processor = AutoImageProcessor.from_pretrained(self.name)
        self.model = AutoModel.from_pretrained(self.name).to("cuda").eval()

    def feature(self, image, box):
        import torch.nn.functional as F
        box = clip_box(box, image.width, image.height)
        if box is None:
            raise ValueError("Invalid appearance crop")
        crop = image.crop((math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])))
        inputs = self.processor(images=crop, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            feature = self.model(**inputs).last_hidden_state[:, 0].float()
        return F.normalize(feature, dim=-1).cpu().numpy()[0]


class Segmenter:
    def __init__(self, run, checkpoint):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        self.torch = torch
        self.predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
            device="cuda", apply_postprocessing=False)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.state = self.predictor.init_state(
                video_path=str(run / "frames"), offload_video_to_cpu=True, offload_state_to_cpu=True)

    def masks(self, frame_id):
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, ids, logits = next(self.predictor.propagate_in_video(
                self.state, start_frame_idx=frame_id, max_frame_num_to_track=0, reverse=False))
            return {int(target): (logits[i, 0] > 0).cpu().numpy() for i, target in enumerate(ids)}

    def prompt(self, frame_id, target_id, box):
        import numpy as np
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, ids, logits = self.predictor.add_new_points_or_box(
                inference_state=self.state, frame_idx=frame_id, obj_id=target_id,
                box=np.asarray(box, dtype=np.float32))
            return {int(target): (logits[i, 0] > 0).cpu().numpy() for i, target in enumerate(ids)}
