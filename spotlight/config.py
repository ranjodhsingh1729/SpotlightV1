from dataclasses import dataclass

@dataclass
class Config:
    # I/O
    input_device: int
    output_device: int = -1
    output_width: int = 640
    output_height: int = 480

    # Auto Framing
    framing_downscaled_width: int = 640
    framing_downscaled_height: int = 480
    framing_temporal_smoothing_factor: float = 0.10

    # Frame Padding (TODO)
    padding_x_left: float = 0.00
    padding_x_right: float = 0.00
    padding_y_top: float = 1.00
    padding_y_bottom: float = 1.00

    # Selfie Segmentation
    segmentation_downscaled_width: int = 640
    segmentation_downscaled_height: int = 480
    segmentation_mask_blur_kernel: int = 37
    segmentation_background_blur_kernel: int = 73
