import cv2
import numpy as np
import mediapipe as mp

from .io import IO

class Pipeline:
    def __init__(self, config):
        # Shouldn't it be the pipeline
        # which should initialize io_mgr
        self.io_mgr = IO(config)
        self.config = config
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=0, # short-range model
            min_detection_confidence=0.5,
        )
        self.selfie_segmentation = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0 # short-range model
        )

        self.running = None

    def run(self):
        self.running = True

        smooth_box = [
            0,
            0,
            self.io_mgr.input_width,
            self.io_mgr.input_height
        ]
        target_aspect_ratio = self.config.output_width / self.config.output_height
        while self.running:
            status, frame = self.io_mgr.read()
            if not status:
                raise RuntimeError("Failed to read a frame from the input_device")
            
            # Convert BGR to RGB because of mediapipe
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            downscaled_frame = cv2.resize(
                frame,
                (
                    self.config.framing_downscaled_height,
                    self.config.framing_downscaled_width
                ),
                interpolation=cv2.INTER_AREA
            )

            new_box = None
            face_detection_results = self.face_detection.process(downscaled_frame)
            if (face_detection_results.detections):
                box = face_detection_results.detections[0].location_data.relative_bounding_box

                x1 = int(box.xmin * self.io_mgr.input_width)
                y1 = int(box.ymin * self.io_mgr.input_height)
                x2 = int((box.xmin + box.width) * self.io_mgr.input_width)
                y2 = int((box.ymin + box.height) * self.io_mgr.input_height)

                box_width = x2 - x1
                box_height = y2 - y1
                
                x1 -= int(box_width * self.config.padding_x_left)
                x2 += int(box_width * self.config.padding_x_right)
                y1 -= int(box_height * self.config.padding_y_top)
                y2 += int(box_height * self.config.padding_y_bottom)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(self.io_mgr.input_width, x2)
                y2 = min(self.io_mgr.input_height, y2)

                # Validity Check Just To Be Sure
                if (x1 < x2 and y1 < y2):
                    new_box = [x1, y1, x2, y2]
            
            if new_box:
                smooth_box = [
                    int(
                        self.config.framing_temporal_smoothing_factor * new
                        + (1 - self.config.framing_temporal_smoothing_factor) * smooth
                    )
                    for new, smooth in zip(new_box, smooth_box)
                ]


            x1, y1, x2, y2 = smooth_box
            # Adjust Aspect Ratio
            box_width = x2 - x1
            box_height = y2 - y1
            box_aspect_ratio = box_width / box_height
            if box_aspect_ratio > target_aspect_ratio:
                # Too wide -> increase height
                new_height = int(box_width / target_aspect_ratio)
                extra = new_height - box_height
                y1 -= extra // 2
                y2 += extra // 2
            else:
                # Too tall -> increase width
                new_width = int(box_height * target_aspect_ratio)
                extra = new_width - box_width
                x1 -= extra // 2
                x2 += extra // 2
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(self.io_mgr.input_width, x2)
            y2 = min(self.io_mgr.input_height, y2)

            framed_frame = frame[y1:y2, x1:x2]
            # Optionally Downscale framed_frame
            segmentation_results = self.selfie_segmentation.process(framed_frame)
            mask = segmentation_results.segmentation_mask

            blurred_mask = cv2.GaussianBlur(
                mask,
                (
                    self.config.segmentation_mask_blur_kernel,
                    self.config.segmentation_mask_blur_kernel
                ),
                0
            )
            blurred_background = cv2.GaussianBlur(
                framed_frame,
                (
                    self.config.segmentation_background_blur_kernel,
                    self.config.segmentation_background_blur_kernel,
                ),
                0
            )

            mask_3channel = cv2.merge([blurred_mask, blurred_mask, blurred_mask])
            blurred_image = (
                framed_frame.astype(np.float32) * mask_3channel
                + blurred_background.astype(np.float32) * (1.0 - mask_3channel)
            ).clip(0, 255).astype(np.uint8)

            blurred_image = cv2.resize(
                blurred_image,
                (
                    self.config.output_width,
                    self.config.output_height,
                ),
                interpolation=cv2.INTER_AREA
            )

            self.io_mgr.write(blurred_image)
