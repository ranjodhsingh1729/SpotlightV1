import sys
import argparse
from dataclasses import fields

import cv2

from .config import Config
from .pipeline import Pipeline
from .init import create_new_webcam


def arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Spotlight CLI"
    )

    for field in fields(Config):
        name = f"--{"-".join(field.name.split("_"))}"
        p.add_argument(name, type=field.type, default=field.default)

    return p

def main() -> None:
    parser = arg_parser()
    args = parser.parse_args()
    config = Config(**vars(args))

    if config.output_device == -1:
        config.output_device = create_new_webcam()

    try:
        pipeline = Pipeline(config)
        pipeline.run()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
