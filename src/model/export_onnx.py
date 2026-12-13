from ultralytics import YOLO

model = YOLO("runs/baseline/weights/best.pt")
model.export(format="onnx", imgsz=640, opset=17, simplify=True)
