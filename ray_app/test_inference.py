#!/usr/bin/env python3
"""Standalone smoke-test: send a real MNIST image to the prediction endpoint."""

import argparse
import json
import sys

import requests
import torchvision


def main():
    parser = argparse.ArgumentParser(description="Test MNIST prediction endpoint")
    parser.add_argument("--index", type=int, default=0, help="Index of test image to send")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL of the Ray Serve app")
    args = parser.parse_args()

    # Load a real test image from torchvision
    dataset = torchvision.datasets.MNIST(root="/tmp/mnist-test-inf", train=False, download=True)
    image, true_label = dataset[args.index]

    # Flatten the PIL image to 784 raw pixel floats (0-255)
    import torchvision.transforms as T
    tensor = T.ToTensor()(image)  # (1, 28, 28) in [0, 1]
    pixel_values = (tensor * 255.0).flatten().tolist()

    print(f"Sending test image index={args.index}  true_label={true_label}")
    resp = requests.post(
        f"{args.url}/predict",
        json={"image": pixel_values},
        timeout=30,
    )

    if resp.status_code != 200:
        print(f"ERROR {resp.status_code}: {resp.text}")
        sys.exit(1)

    result = resp.json()
    print(f"Prediction : {result['prediction']}")
    print(f"Confidence : {result['confidence']:.4f}")
    print(f"True label : {true_label}")
    print(f"Match      : {'YES' if result['prediction'] == true_label else 'NO'}")
    print(f"Probabilities: {json.dumps([round(p, 4) for p in result['probabilities']])}")


if __name__ == "__main__":
    main()
