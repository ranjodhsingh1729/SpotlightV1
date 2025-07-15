import cv2
from pyvirtualcam import Camera, PixelFormat


class IO:
    def __init__(self, config, output_device_fps = 30):
        self.input_device = cv2.VideoCapture(config.input_device)
        self.output_device = Camera(
            width = config.output_width,
            height = config.output_height,
            fps = output_device_fps,
            device = "/dev/video" + str(config.output_device),
            fmt = PixelFormat.RGB
        )
        self.output_height = config.output_height
        self.output_width = config.output_width

        # Test input_device
        self.input_height = None
        self.input_width = None
        status, frame = None, None
        try:
            status, frame = self.read()
            if not status:
                raise RuntimeError("Failed to read first frame from the input_device")
            
            self.input_height, self.input_width = frame.shape[:2]
        except:
            if not status:
                raise RuntimeError("Failed to read first frame from the input_device")
        
        # Test output_device
        try:
            self.output_device.send(frame)
            self.output_device.sleep_until_next_frame()
        except:
            if not status:
                raise RuntimeError("Failed to write first frame from the output_device")

        print(f"Input Resolution: {self.input_width}x{self.input_height}")

    def read(self):
        status, frame = self.input_device.read()
        return status, frame

    def write(self, frame):
        self.output_device.send(frame)
        self.output_device.sleep_until_next_frame()

    def __del__(self):
        self.output_device.close()
